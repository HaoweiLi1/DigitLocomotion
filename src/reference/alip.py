"""ALIP motor references with explicit velocity-command frames and checked native buffers."""

import json
from collections import deque

import numpy as np
from src.paths import CONFIGS

from src.native import _alip as alip
import src.robot as utils


class ControlInfeasible(RuntimeError):
    """A finite robot state for which walking IK cannot produce a command."""


class AlipReference:
    parameter_names = {
        "time_step_period_": "step_period",
        "first_step_scale_": "first_step_scale",
        "swing_toe_differential_rad": "swing_toe_differential_rad",
        "zH_": "walking_height",
        "z_clearance_": "foot_clearance",
        "s_clearance_": "clearance_phase",
        "step_width_": "step_width",
        "stance_hip_yaw_kp": "stance_hip_yaw_kp",
        "kx_body_": "slope_x",
        "ky_body_": "slope_y",
    }

    def __init__(self, init_ctrl_mode=2, flag_torque_only=0, walking_parameters=None,
                 velocity_frame="stance", tracking_config=None,
                 native_yaw_control=None, command_speed_m_s=0.0,
                 reach_saturation: str | None = None, *, history_size: int | None = 2):
        from src.control.straight import StraightLineFeedback

        if tracking_config is not None and init_ctrl_mode != 2:
            raise ValueError("Straight tracking requires the walking controller")
        self.tracking = (
            StraightLineFeedback(tracking_config) if tracking_config is not None else None
        )
        if self.tracking is not None:
            velocity_frame = "world"
        if velocity_frame not in ("stance", "world"):
            raise ValueError("ALIP velocity frame must be stance or world")
        self.velocity_frame = velocity_frame
        if reach_saturation is not None and (
            reach_saturation != "support-height-v1" or init_ctrl_mode != 2
        ):
            raise ValueError(
                "Reach saturation must be support-height-v1 on the uncoordinated walking IK"
            )
        self.reach_saturation = reach_saturation
        self.native_yaw_control = None
        if native_yaw_control is not None:
            from src.control.yaw import HeadingYawControl

            if init_ctrl_mode != 2 or not np.isfinite(command_speed_m_s):
                raise ValueError("Native contact yaw requires walking and a finite speed")
            self.native_yaw_control = HeadingYawControl(native_yaw_control, command_speed_m_s)
            if (native_yaw_control["allocation"] != "contact"
                    or native_yaw_control["flight_scale"] != 0):
                raise ValueError("Native contact yaw requires contact allocation and zero flight")
        self.init_ctrl_mode = (
            init_ctrl_mode  # 0: standing_analytic, 1: standing_numeric, 2: walking
        )
        self.flag_torque_only = flag_torque_only  # 0: use AR method, 1: feedforward torque only
        self.controller = alip.AlipController()
        if walking_parameters is None and init_ctrl_mode == 2:
            walking_parameters = json.loads((CONFIGS / "walking_pd.json").read_text())[
                "walking_parameters"
            ]
        self.walking_parameters = dict(walking_parameters or {})
        unknown = self.walking_parameters.keys() - self.parameter_names.keys()
        if unknown:
            raise ValueError(f"Unsupported ALIP parameters: {sorted(unknown)}")
        for name, value in self.walking_parameters.items():
            if not np.isfinite(value):
                raise ValueError(f"Non-finite ALIP parameter: {name}")
            elif name == "first_step_scale_" and not 0 < value <= 1:
                raise ValueError("First step scale must be in (0, 1]")
            elif name in ("time_step_period_", "zH_") and value <= 0:
                raise ValueError(f"Positive ALIP parameter required: {name}")
            elif name in ("z_clearance_", "step_width_", "stance_hip_yaw_kp") and value < 0:
                raise ValueError(f"Nonnegative ALIP parameter required: {name}")
            elif name == "s_clearance_" and not 0 < value < 1:
                raise ValueError("Clearance phase must lie inside (0, 1)")
        """Initialize the limits for the ALIP controller."""
        self.command = alip.Command()
        self.observation = alip.Observation()
        self.limits = alip.Limits()
        self.limits.torque_limit = utils.TORQUE_LIMITS
        self.limits.damping_limit = utils.DAMPING_LIMITS
        self.limits.velocity_limit = utils.WALKING_SPEED_LIMITS

        self.target_position = np.zeros(utils.NUM_MOTORS)
        self.target_velocity = np.zeros(utils.NUM_MOTORS)
        self.stance_leg_output = np.zeros(1)

        self.desired_velocity = (0.0, 0.0)
        self.target_history = deque(maxlen=history_size)

    def initialize(self):
        if self.tracking is not None:
            self.tracking.reset()
        self.target_history.clear()
        self.target_position[:] = 0
        self.target_velocity[:] = 0
        self.stance_leg_output[:] = 0
        self.controller.initialize(self.init_ctrl_mode, self.flag_torque_only)
        self.controller.heading_correction = 0.0
        self.controller.external_hip_yaw_weight = 0.0
        self.controller.saturate_walking_ik = self.reach_saturation is not None
        if self.native_yaw_control is not None:
            self.native_yaw_control.reset()
        self.controller.set_initial_standing_gains()
        self.controller.set_initial_walking_gains()
        self.controller.world_velocity_commands = self.velocity_frame == "world"
        self.controller.first_step_scale = self.walking_parameters.get("first_step_scale_", 1.0)
        for name, value in self.walking_parameters.items():
            setattr(self.controller, self.parameter_names[name], value)

    @property
    def duration(self) -> float:
        """Read the live step period in seconds, including scheduled changes."""
        return self.controller.step_period

    def targets(self, physics, command) -> tuple:
        """Return measured and target motor motion and the support leg."""
        _, _, q, dq, qd, dqd, stance = self.update(physics, command)
        return q, dq, qd.copy(), dqd.copy(), int(stance[0])

    def effective_parameters(self):
        return {name: getattr(self.controller, attr) for name, attr in self.parameter_names.items()
                if name not in ("stance_hip_yaw_kp", "swing_toe_differential_rad")
                or name in self.walking_parameters}

    def update(self, p, desired_velocity=(0.0, 0.0)):
        """Update owned target buffers from the actual simulator observation.

        Desired velocity has two components [m/s] in the configured world/stance frame.
        Return the command, observation, measured motor pose/rate, desired motor pose/rate
        and stance buffer. Motor arrays have length 20; returned buffers remain owned by
        this reference and are updated by subsequent calls. Simulator state is not assigned.
        """

        if p.backend == "mujoco":
            if getattr(self, "_limit_model", None) is not p.m:
                self.limits.torque_limit = utils.model_torque_limits(
                    p.m, utils.MOTOR_NAMES, utils.TORQUE_LIMITS
                )
                self._limit_model = p.m
            self.observation = utils.read_mujoco(p.m, p.d, self.observation)
        elif p.backend == "pybullet":
            self.observation = utils.read_bullet(p, self.observation)
        else:
            raise ValueError("Physics engine not recognized")

        if self.tracking is not None:
            if p.backend != "mujoco":
                raise ValueError("Straight tracking currently supports MuJoCo only")
            desired_velocity, correction = self.tracking.update(
                float(p.d.time), p.d.qpos, p.d.qvel, desired_velocity,
            )
            self.controller.heading_correction = correction
        if self.native_yaw_control is not None and self.native_yaw_control.activation:
            from src.simulation.contacts import FootContactLoads

            if (p.backend != "mujoco" or self.tracking is None or self.velocity_frame != "world"
                    or self.tracking.config["yaw_limit_rad"] > .04):
                raise ValueError("Native contact yaw requires bounded straight MuJoCo tracking")
            if getattr(self, "_native_yaw_model", None) is not p.m:
                self._native_yaw_loads = FootContactLoads(p.m)
                self._native_yaw_model = p.m
            roll, pitch, heading = utils.quaternion_to_euler(*p.d.qpos[3:7])
            rate = (np.sin(roll) * p.d.qvel[4] + np.cos(roll) * p.d.qvel[5]) / np.cos(pitch)
            stance = int(self.stance_leg_output[0]) or -1
            offsets = self.native_yaw_control.update(
                heading, rate, self._native_yaw_loads.read(p.m, p.d), stance, correction,
                float(p.m.opt.timestep),
            )
            self.controller.external_hip_yaw_target = offsets
            self.controller.external_hip_yaw_weight = self.native_yaw_control.activation
        self.desired_velocity = desired_velocity

        try:
            self.controller.update(
                self.command,
                self.target_position,
                self.target_velocity,
                self.stance_leg_output,
                self.desired_velocity,
                self.observation,
                self.limits,
            )
        except alip.WalkingIKInfeasible as exc:
            detail = self.controller.walking_ik_failure
            raise ControlInfeasible(f"{exc}; {detail}" if detail else str(exc)) from exc

        motor_position = self.observation.motor.position
        motor_velocity = self.observation.motor.velocity

        self.target_history.append(self.target_position.copy())

        return (
            self.command,
            self.observation,
            motor_position,
            motor_velocity,
            self.target_position,
            self.target_velocity,
            self.stance_leg_output,
        )
