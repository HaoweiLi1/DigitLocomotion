"""Residual locomotion with explicit task versions and terminal control failures."""

import json
import math

import mujoco
import numpy as np

from src import robot as utils
from src.control import Command, WalkingState
from src.control.pd import FeedforwardPD
from src.control.speed_envelope import SpeedEnvelope
from src.control.stance_moment import StanceYawMoment
from src.control.traction import SupportDamping
from src.learning.rollout import StepMetrics
from src.paths import feedback_config, ROOT
from src.reference.planner import PythonGait
from src.simulation.contacts import ExitPlane, FootContactLoads, record_loads
from src.simulation.mujoco import MotorSpeedLimit, MujocoSimulation

SPEED_STARTUP_SECONDS = 2.0
REWARD_VERSIONS = ("instant-v1", "filtered-v2", "terrain-v4", "speed-v1", "speed-yaw-v1")
# Every controller key has a reader; an unknown key would otherwise change nothing silently.
CONTROL_KEYS = frozenset((
    "kp", "kd_ratio", "feed_forward_torque", "walking_parameters", "speed_schedule",
    "whole_body_yaw", "native_yaw_control", "mpc_forward_reference", "reach_saturation",
    "fourier_support_coordination", "fourier_height_transition_seconds", "fourier_step_reach_m",
    "support_damping",
))


def _filtered_speed_target(
    speed_m_s: float, time_s: float, time_constant_s: float,
) -> float:
    """First-order filtered target (m/s) for the controller's linear startup ramp.

    Solve tau * dv/dt + v = speed * min(t / ramp, 1), with v(0) = 0.
    This target depends only on the task command, never on policy corrections.
    """
    ramp = SPEED_STARTUP_SECONDS
    t = min(time_s, ramp)
    target = speed_m_s / ramp * (t + time_constant_s * np.expm1(-t / time_constant_s))
    if time_s > ramp:
        target = speed_m_s + (target - speed_m_s) * np.exp(-(time_s - ramp) / time_constant_s)
    return float(target)


class LocomotionEnv:
    retention_training = False
    observation_dim = 60
    action_dim = 4
    action_indices = np.array([2, 3, 8, 9])

    def __init__(
        self,
        qpos_file=None,
        goal=0.3,
        max_steps=500,
        limit_torque=True,
        reference="alip",
        action_repeat=40,
        action_limit=0.02,
        desired_velocity=(0.05, 0.0),
        initial_velocity_noise=0.0,
        seed=7,
        task_mode="goal",
        reward_version="instant-v1",
        control_config=None,
        fourier_config=None,
        terrain_config=None,
        path_feedback=None,
        model_variation=None,
        action_layout=None,
        planner=None,
    ):
        from src.native import _alip

        if planner is not None:
            if reference != "custom" or reward_version != "filtered-v2":
                raise ValueError("Python planners use the custom walking baseline")
        elif reference not in ("alip", "fourier"):
            raise ValueError("Reference must be alip or fourier")
        if task_mode not in ("goal", "velocity"):
            raise ValueError("Task mode must be goal or velocity")
        if reward_version not in REWARD_VERSIONS:
            raise ValueError("Unknown reward version")
        unknown = set(control_config or {}) - CONTROL_KEYS
        if unknown:
            raise ValueError(f"Unsupported control configuration keys: {sorted(unknown)}")
        if reward_version != "instant-v1" and task_mode != "velocity":
            raise ValueError("Filtered velocity reward requires the velocity task")
        if goal <= 0 or max_steps <= 0 or action_repeat <= 0 or action_limit <= 0:
            raise ValueError("Positive goal, episode length, action repeat and limit required")
        terrain_task = reward_version == "terrain-v4"
        self.terrain_task = terrain_task
        # speed-yaw-v1 pairs one yaw action with opposite left/right hip corrections.
        self.symmetric_speed = reward_version == "speed-yaw-v1"
        self.speed_task = reward_version == "speed-v1" or self.symmetric_speed
        if self.speed_task and (reference != "alip" or action_limit != 1.0
                                or desired_velocity[1] != 0):
            raise ValueError("speed-v1 requires forward ALIP and normalized action_limit=1")
        self.hip_knee = action_layout == "hip-knee-v1"
        self.combined = action_layout == "combined-v1"
        if action_layout is not None and not (
            (self.hip_knee or self.combined) and self.symmetric_speed
            and "speed_schedule" in (control_config or {})
        ):
            raise ValueError(f"{action_layout} requires the scheduled speed-yaw-v1 task")
        self.path_feedback = None
        path_task = self.speed_task or terrain_task
        if path_feedback is not None and not path_task:
            raise ValueError("Path feedback requires terrain-v4 or a speed task")
        if path_task:
            self.path_feedback = (
                feedback_config("path_feedback_v4")
                if path_feedback is None else dict(path_feedback)
            )
            if set(self.path_feedback) != {
                "position_gain", "velocity_gain", "max_lateral_velocity"
            }:
                raise ValueError("Path feedback requires exactly its three declared fields")
            values = list(self.path_feedback.values())
            if not np.isfinite(values).all() or min(values) < 0:
                raise ValueError("Path feedback gains and velocity limit must be nonnegative")
        if (terrain_config and not terrain_task and planner is None
                and "speed_schedule" not in (control_config or {})):
            raise ValueError("Terrain requires terrain-v4 or a scheduled controller")
        if terrain_task and (reference != "alip" or desired_velocity[1] != 0):
            raise ValueError("Terrain tasks currently support forward ALIP walking only")
        self.desired_velocity = np.asarray(desired_velocity, dtype=np.float64)
        self.initial_velocity_noise = float(initial_velocity_noise)
        if self.desired_velocity.shape != (2,) or not np.isfinite(self.desired_velocity).all():
            raise ValueError("Expected two finite desired velocities")
        # A long walk must not run off the end of a short height map.
        peak_speed = getattr(self, "initial_target", abs(self.desired_velocity[0]))
        for _, speed in getattr(self, "command_plan", ()):
            peak_speed = max(peak_speed, speed)
        distance = peak_speed * max_steps * action_repeat * .0005
        self.physics = MujocoSimulation(terrain_config=terrain_config, variation=model_variation,
                                        exit_length=max(50., distance + 10.))
        self.speed_envelope = SpeedEnvelope(self.physics)
        self.reference = reference
        self.task_mode = task_mode
        self.reward_version = reward_version
        self._configure_spaces_and_rewards()
        self.qpos_file = qpos_file
        self.goal = float(goal)
        self.max_steps = int(max_steps)  # Control decisions, not physics steps.
        self.action_repeat = int(action_repeat)
        self.control_dt = self.action_repeat * self.physics.m.opt.timestep
        self.action_limit = float(action_limit)
        if not np.isfinite(initial_velocity_noise) or initial_velocity_noise < 0:
            raise ValueError("Initial velocity noise must be finite and nonnegative")
        self.rng = np.random.default_rng(seed)
        self.lateral_boundary_m = 0.3  # World-y distance from the start that ends an episode.
        self.mass_kg = float(self.physics.m.body_mass.sum())
        self._configure_control(control_config, limit_torque, fourier_config, planner)
        self.observation = _alip.Observation()
        self._video_runout = False
        self.termination = False
        self.truncated = False
        self.steps = self.physics_steps = 0
        self.last_info = {}
        # Speed observations retain the three applied physical corrections in both contracts.
        self.last_action = np.zeros(
            3 if self.symmetric_speed and self.action_dim == 2 else self.action_dim
        )
        self.last_target = np.zeros(20)
        self.stance = -1
        self.stance_start_time = 0.0
        self.contacts = np.zeros(2)
        self.initial_xyz = np.zeros(3)
        self.filtered_velocity = np.zeros(2)
        self.target_limit_events = 0
        self.cycle_count = 0
        self.cycle_velocity = np.zeros(2)
        self.terrain_contact_steps = 0
        self.reference_velocity = self.desired_velocity.copy()

    def _configure_spaces_and_rewards(self) -> None:
        """Match action and observation layouts to the selected reward version."""
        reward_version, task_mode = self.reward_version, self.task_mode
        filtered = reward_version != "instant-v1"
        self.reward_weights = dict(
            progress=20.0 if task_mode == "goal" else 0.0,
            survival=0.2 if task_mode == "goal" or filtered else 1.0,
            forward_velocity=0.0 if filtered else 2.0 if task_mode == "goal" else 20.0,
            lateral_velocity=0.0 if filtered else 5.0 if task_mode == "goal" else 20.0,
            tracking=0.8 if filtered else 0.0,
            velocity_scale=0.05,
            tilt=2.0,
            lateral_position=1.0,
            action=0.05,
            action_change=0.02,
            failure=10.0,
            goal_bonus=5.0,
        )
        self.observation_dim = 62 if reward_version == "filtered-v2" else 60
        if self.terrain_task:
            self.action_indices = np.array([0, 2, 3, 6, 8, 9])
            self.action_dim = 6
            self.observation_dim = 79
            self.reward_weights.update(
                survival=1.0, tracking=2.0, velocity_scale=0.1, lateral_position=10.0, tilt=4.0
            )
        if self.speed_task:
            # Two yaw corrections and one ALIP forward-command correction, all normalized.
            self.action_indices = np.array([1, 7])
            self.action_dim, self.observation_dim = (2 if self.symmetric_speed else 3), 64
            self.reward_weights.update(
                survival=1.0, tracking=2.0, velocity_scale=0.25, forward_velocity=2.0,
                lateral_position=10.0, tilt=4.0, heading=2.0,
            )
            self.reference_action = np.zeros(3)
            if self.hip_knee:
                self.action_indices = LocomotionEnv.action_indices
                self.action_dim, self.observation_dim = 4, 65
            if self.combined:
                self.action_dim, self.observation_dim = 6, 67
            if self.symmetric_speed:
                self.reward_weights.update(
                    velocity_scale=0.05, filtered_forward_velocity=32.0, heading_error=8.0,
                    predicted_heading_error=2.0, yaw_rate=2.0,
                )
            self.reward_weights.update(
                heading_scale=0.15, heading_prediction=1.0, heading_prediction_seconds=0.25
            )
        self.terrain_scan_offsets = np.array(
            [(x, y) for x in (-0.2, 0.0, 0.2, 0.4, 0.6) for y in (-0.3, 0.0, 0.3)]
        )

    def _configure_control(self, control_config, limit_torque, fourier_config, planner) -> None:
        """Build the reference and tracking controller with the loaded model's limits."""
        reference = self.reference
        self.pd = FeedforwardPD(limit_torque=limit_torque, config=control_config)
        self.control_config = self.pd.config
        self.reach_saturation = "reach_saturation" in self.control_config
        if self.reach_saturation and self.control_config["reach_saturation"] != "support-height-v1":
            raise ValueError("reach_saturation must be support-height-v1")
        if "native_yaw_control" in self.control_config and (reference != "alip" or self.speed_task):
            raise ValueError("Native yaw control requires the nonlearning ALIP reference adapter")
        self.swing_yaw_scale = 1.0
        self.yaw_action_scale = 1.0  # Scheduled weight of the policy's hip-yaw correction.
        self.speed_feedforward = 0.0  # Scheduled forward-command offset, in m/s.
        self.pd.torque_limits = utils.model_torque_limits(
            self.physics.m, utils.MOTOR_NAMES[:12], utils.TORQUE_LIMITS[:12]
        )
        self.recovery = None
        self.support_height = None
        self.whole_body_yaw = None
        if "whole_body_yaw" in self.control_config:
            self.whole_body_yaw = StanceYawMoment(
                self.physics.m, self.control_config["whole_body_yaw"], self.desired_velocity[0]
            )
        self.support_damping = None
        if "support_damping" in self.control_config:
            self.support_damping = SupportDamping(
                self.physics.m, self.control_config["support_damping"]
            )
        if planner is not None:
            self.gait = PythonGait(planner)
        elif reference == "alip":
            from src.reference.alip import AlipReference

            self.gait = AlipReference(
                init_ctrl_mode=2, walking_parameters=self.control_config.get("walking_parameters"),
                velocity_frame="world" if self.path_feedback is not None else "stance",
                native_yaw_control=self.control_config.get("native_yaw_control"),
                command_speed_m_s=self.desired_velocity[0],
                reach_saturation=self.control_config.get("reach_saturation"),
            )
            self.gait.initialize()
            self.control_config["walking_parameters"] = self.gait.effective_parameters()
        else:
            from src.reference.fourier import FourierReference

            self.gait = FourierReference(balance_feedback=True, control_config=self.control_config)
            self.config = fourier_config or json.loads((ROOT / "configs/fourier.json").read_text())
        self.mpc_forward_impact_scale = None
        if "mpc_forward_reference" in self.control_config:
            if (getattr(self, "method", None) != "mpc"
                    or self.control_config["mpc_forward_reference"] != "period-mean-v1"):
                raise ValueError("period-mean-v1 requires the classical ALIP-MPC controller")
            gait = self.control_config["walking_parameters"]
            half_phase = 0.5 * gait["time_step_period_"] * math.sqrt(9.81 / gait["zH_"])
            # Symmetric LIP step: displacement = 2 * impact_speed * tanh(omega*T/2) / omega.
            self.mpc_forward_impact_scale = half_phase / math.tanh(half_phase)
        self.target_bounds = np.tile([-np.inf, np.inf], (12, 1))
        for i, name in enumerate(utils.MOTOR_NAMES[:12]):
            joint = utils.digit_id(self.physics.m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint < 0:
                raise KeyError(f"Missing controlled joint: {name}")
            if self.physics.m.jnt_limited[joint]:
                self.target_bounds[i] = self.physics.m.jnt_range[joint]

    def effective_configuration(self):
        """Describe the configured gait, control timing and measurement units."""
        if self.reference == "custom":
            filter_settings = dict(
                velocity_filter=dict(source="GaitTarget.step_period", multiplier=2.0),
                heading_termination_radians=0.5,
            )
        else:
            filter_settings = dict(velocity_filter_seconds=2 * self.gait.duration)
        configuration = dict(
            reference=self.reference,
            native=self.gait.effective_parameters() if self.reference == "alip" else None,
            pd=dict(
                kp=self.pd.kp,
                kd=self.pd.kd.tolist(),
                feed_forward_torque=self.pd.feed_forward_torque,
                torque_limits=self.pd.torque_limits.tolist(),
                limit_torque=self.pd.limit_torque,
            ),
            fourier=self.config if self.reference == "fourier" else None,
            reward_version=self.reward_version,
            reward_weights=self.reward_weights,
            **filter_settings,
            observation_dim=self.observation_dim,
            action_indices=self.action_indices.tolist(),
            action_limit=self.action_limit,
            motor_speed_envelope=dict(
                version="control-braking-v2", joint_names=self.speed_envelope.names,
                braking_start_fraction=self.speed_envelope.start_fraction,
                joint_speed_limits_rad_s=self.speed_envelope.speed_limits.tolist(),
            ),
            physics_dt=float(self.physics.m.opt.timestep),
            action_repeat=self.action_repeat,
            control_dt=self.control_dt,
            terrain=self.physics.terrain.config,
            velocity_command_frame=self.gait.velocity_frame if self.reference == "alip" else None,
            path_feedback=self.path_feedback,
            model_variation=self.physics.variation,
            total_mass_kg=self.mass_kg,
        )
        if self.physics.terrain.config["kind"] == "heightfield":
            field = self.physics.terrain.relief
            configuration["heightfield"] = dict(
                shape=list(field.heights.shape), grid_m=field.grid,
                origin_xy_m=[field.start, -field.width / 2],
                length_m=field.length, width_m=field.width,
            )
        if self.speed_task:
            configuration.update(
                action_units="normalized", joint_residual_scale_rad=0.04,
                forward_command_scale_m_s=0.8, startup_ramp_seconds=SPEED_STARTUP_SECONDS,
                heading_termination_radians=0.5,
                action_mapping=("[yaw, forward] -> [yaw, -yaw, forward]"
                                if self.symmetric_speed else "[left_yaw, right_yaw, forward]"),
            )
        if self.hip_knee:
            configuration.update(
                action_layout="hip-knee-v1",
                action_mapping="[left hip pitch, left knee, right hip pitch, right knee]",
                forward_command_scale_m_s=0.0,
            )
        if self.combined:
            configuration.update(
                action_layout="combined-v1",
                action_mapping=("[yaw, forward, left hip pitch, left knee, "
                                "right hip pitch, right knee]"),
            )
        if self.mpc_forward_impact_scale is not None:
            configuration.update(mpc_forward_reference=self.control_config["mpc_forward_reference"],
                                 mpc_forward_impact_scale=self.mpc_forward_impact_scale)
        if self.whole_body_yaw is not None:
            configuration["whole_body_yaw"] = dict(self.whole_body_yaw.config)
        if self.reach_saturation:
            configuration["reach_saturation"] = self.control_config["reach_saturation"]
        if self.support_damping is not None:
            configuration["support_damping"] = self.control_config["support_damping"]
        return configuration

    def _phase(self) -> float:
        """Return the current step fraction, including ALIP's shorter first step."""
        period = self.gait.duration
        if period is None:
            return 0.0
        if self.reference == "alip" and self.stance_start_time == 0:
            period *= self.control_config["walking_parameters"].get("first_step_scale_", 1.0)
        elapsed = self.physics.d.time - self.stance_start_time
        return float(np.clip(elapsed / period, 0.0, 1.0))

    def walking_state(self) -> WalkingState:
        """Sample physical values without exposing policy-specific observation indices."""
        d = self.physics.d
        motors = utils.read_mujoco(self.physics.m, d, self.observation).motor
        return WalkingState(
            time=float(d.time), vx=float(self.filtered_velocity[0]),
            vy=float(self.filtered_velocity[1]), yaw=self._heading_error(),
            yaw_rate=self._yaw_rate(), stance=self.stance, phase=self._phase(),
            position=motors.position[:12].copy(), velocity=motors.velocity[:12].copy(),
            physics=self.physics,
        )

    def _reference(self):
        """Generate one reference and update the shared stance clock."""
        command = self.desired_velocity
        if self.reference == "alip":
            if self.path_feedback is not None:
                command = self.desired_velocity.copy()
                feedback = self.path_feedback
                lateral = self.physics.d.qpos[1] - self.initial_xyz[1]
                correction = -(feedback["position_gain"] * lateral
                               + feedback["velocity_gain"] * self.filtered_velocity[1])
                bound = feedback["max_lateral_velocity"]
                command[1] += np.clip(correction, -bound, bound)
            if self.speed_task:
                command = command.copy()
                # The scheduled feedforward shares the 0.8 m/s forward-correction range.
                offset = self.speed_feedforward + 0.8 * self.reference_action[-1]
                if self.support_height is not None:
                    offset -= self.support_height.forward_relief_m_s
                self.forward_offset = float(np.clip(offset, -0.8, 0.8))
                self.forward_feedforward_used = self.speed_feedforward
                command[0] += self.forward_offset
                command[0] *= min(float(self.physics.d.time) / SPEED_STARTUP_SECONDS, 1.0)
            self.reference_velocity = command.copy()
            if self.mpc_forward_impact_scale is not None:
                command[0] *= self.mpc_forward_impact_scale
        if self.reference == "custom":
            target = self.gait.targets(self.walking_state(), Command(*command))
        else:
            target = self.gait.targets(self.physics, command)
        q, dq, qd, dqd, current_stance = target
        self.last_target = qd.copy()
        if current_stance != self.stance:
            self.stance_start_time = float(self.physics.d.time)
            if current_stance == -1:
                elapsed = self.physics.d.time - self.cycle_start_time
                if elapsed > 0:
                    self.cycle_velocity = (self.physics.d.qpos[:2] - self.cycle_start_xy) / elapsed
                    self.cycle_count += 1
                self.cycle_start_time = float(self.physics.d.time)
                self.cycle_start_xy = self.physics.d.qpos[:2].copy()
        self.stance = current_stance
        return target

    def _heading_error(self) -> float:
        """Wrapped base yaw relative to the world-frame velocity bearing, in radians."""
        yaw = utils.quaternion_to_euler(*self.physics.d.qpos[3:7])[2]
        bearing = np.arctan2(self.desired_velocity[1], self.desired_velocity[0])
        return float(np.arctan2(np.sin(yaw - bearing), np.cos(yaw - bearing)))

    def _yaw_rate(self) -> float:
        """World Euler yaw rate (rad/s) from MuJoCo's body-frame angular velocity."""
        roll, pitch, _ = utils.quaternion_to_euler(*self.physics.d.qpos[3:7])
        velocity = self.physics.d.qvel
        return float((np.sin(roll) * velocity[4] + np.cos(roll) * velocity[5]) / np.cos(pitch))

    def _state(self):
        m, d = self.physics.m, self.physics.d
        obs = utils.read_mujoco(m, d, self.observation)
        self.contacts[:] = 0
        for contact in d.contact:
            bodies = (m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2])
            for i, side in enumerate(("left", "right")):
                if any(
                    b in bodies
                    for b in (
                        utils.digit_id(m, mujoco.mjtObj.mjOBJ_BODY, side + "-foot"),
                        utils.digit_id(m, mujoco.mjtObj.mjOBJ_BODY, side + "-toe-roll"),
                    )
                ):
                    self.contacts[i] = 1
        phase = 2 * np.pi * self._phase()
        state = np.concatenate(
            (
                obs.motor.position[:12],
                obs.motor.velocity[:12] / np.asarray(utils.VELOCITY_LIMITS[:12]),
                (self.last_target[:12] - obs.motor.position[:12]),
                d.qpos[3:7],
                obs.base.linear_velocity,
                obs.base.angular_velocity,
                [d.qpos[2] - self.initial_xyz[2]],
                d.qpos[:2] - self.initial_xyz[:2],
                [np.sin(phase), np.cos(phase), self.stance],
                self.contacts,
                self.desired_velocity,
                self.last_action / self.action_limit,
            )
        )
        if self.reward_version != "instant-v1":
            state = np.concatenate((state, self.filtered_velocity))
        if self.terrain_task:
            ground_z = self.physics.terrain.height(d.qpos[:2])
            state[46] = (d.qpos[2] - ground_z - self.initial_xyz[2]) / 0.2
            # Forward position is irrelevant to a local controller and grows without bound.
            state[47] = (self.filtered_velocity[0] - self.desired_velocity[0]) / 0.1
            state[48] /= 0.3
            scan = self.physics.terrain.height(d.qpos[:2] + self.terrain_scan_offsets)
            state = np.concatenate((state, (scan - ground_z) / 0.05))
        if self.speed_task:
            state[47] = (self.filtered_velocity[0] - self.desired_velocity[0]) / 0.5
            state[48] /= 0.3
            # Stance-signed features expose the opposite stance/swing yaw correction signs.
            state = np.concatenate((state, [
                self.stance * self._heading_error() / 0.1,
                self.stance * obs.base.angular_velocity[2] / 0.5,
                min(float(d.time) / SPEED_STARTUP_SECONDS, 1.0),
            ]))
        if state.shape != (self.observation_dim,) or not np.isfinite(state).all():
            raise RuntimeError("Invalid RL observation")
        return state

    def _reason(self):
        d = self.physics.d
        tilt = np.arccos(np.clip(1 - 2 * np.sum(d.qpos[4:6] ** 2), -1, 1))
        self.decision_peak_tilt = max(self.decision_peak_tilt, float(tilt))
        self.decision_peak_lateral = max(
            self.decision_peak_lateral, abs(float(d.qpos[1] - self.initial_xyz[1]))
        )
        height = d.qpos[2]
        if self.physics.terrain.end > 0:
            height -= self.physics.terrain.height(d.qpos[:2])
        if height <= 0.8 or height >= 1.2 or tilt >= 0.8:
            return "fall"
        if abs(d.qpos[1] - self.initial_xyz[1]) >= self.lateral_boundary_m:
            return "lateral_boundary"
        if (self.speed_task or self.reference == "custom") and abs(self._heading_error()) >= 0.5:
            return "heading_boundary"
        if self.task_mode == "goal" and d.qpos[0] - self.initial_xyz[0] >= self.goal:
            return "goal_reached"
        return None

    def _tracking_torque(self, q, dq, qd, dqd, stance):
        """Bound motor targets and compute the applied PD effort in newton-metres."""
        bounded = np.clip(qd[:12], self.target_bounds[:, 0], self.target_bounds[:, 1])
        self.target_limit_events += int(np.count_nonzero(bounded != qd[:12]))
        outward = ((qd[:12] >= self.target_bounds[:, 1]) & (dqd[:12] > 0)) | (
            (qd[:12] <= self.target_bounds[:, 0]) & (dqd[:12] < 0)
        )
        dqd[:12][outward] = 0.0
        qd[:12] = bounded
        return self.pd.update(q, dq, qd, dqd, stance)

    def _yaw_residual(self, action, stance):
        """Resolve the existing left/right hip offsets once for this physics step [rad]."""
        residual = 0.04 * self.yaw_action_scale * action[:2] if self.speed_task else action
        if self.speed_task and self.swing_yaw_scale != 1.0:
            residual[1 if stance == -1 else 0] *= self.swing_yaw_scale
        return residual

    def resume_for_video(self) -> bool:
        """Allow unscored control after a corridor failure, keeping physical stops active."""
        if not self.termination or self.last_info["termination_reason"] not in (
            "heading_boundary", "lateral_boundary"
        ):
            return False
        self._video_runout = True
        self.termination = False
        return True

    def _prepare_action(self, action):
        """Validate a decision once and expand symmetric hip commands."""
        if self.termination:
            raise RuntimeError("Reset the environment after episode termination")
        action = np.asarray(action, dtype=np.float64)
        if (
            action.shape != (self.action_dim,)
            or not np.isfinite(action).all()
            or np.any(abs(action) > self.action_limit + 1e-12)
        ):
            count = "four" if self.action_dim == 4 else str(self.action_dim)
            units = "normalized actions" if self.speed_task else "residual angles"
            raise ValueError(f"Expected {count} bounded finite {units}")
        if self.combined:
            self.reference_action[:] = (action[0], -action[0], action[1])
        elif self.speed_task and not self.hip_knee:
            if self.symmetric_speed:
                action = np.r_[action[0], -action[0], action[1]]
            self.reference_action = action[:3].copy()
        return action

    def _motor_effort(self, action, q, dq, qd, dqd, stance):
        """Apply residuals, track targets and bound the effort for one physics tick."""
        offset = None
        if self.hip_knee:
            qd[self.action_indices] += 0.04 * action
        else:
            if self.combined:
                qd[LocomotionEnv.action_indices] += 0.04 * action[2:]
            offset = self._yaw_residual(self.reference_action if self.combined else action,
                                        stance)
            qd[self.action_indices] += offset
        torque, names = self._tracking_torque(q, dq, qd, dqd, stance)
        yaw_active = self.whole_body_yaw is not None and self.whole_body_yaw.active
        if yaw_active or self.support_damping is not None:
            caps = utils.model_torque_limits(
                self.physics.m, names,
                np.array(utils.TORQUE_LIMITS)[[utils.MOTOR_NAMES.index(n) for n in names]],
            )
        if yaw_active:
            torque = self.whole_body_yaw.update(
                self.physics.d, torque, names, caps, self._heading_error(), self._yaw_rate(),
                stance=stance,
            )
            if self.recovery and self.recovery.active and self.recovery.assist_roll:
                self.recovery.apply_roll(torque, names, caps, self.whole_body_yaw.last)
        if self.support_damping is not None:
            torque = self.support_damping.apply(torque, names, caps)
        yaw_rate = self._yaw_rate() if self.symmetric_speed else 0.0
        torque = self.speed_envelope.apply(torque, names, self.physics.motor_speed())
        return torque, names, offset, yaw_rate

    def _track_traversal(self):
        """Record contact and exit dwell at the physics rate."""
        d = self.physics.d
        terrain = self.physics.terrain
        if terrain.sections[0][1] - 1 < d.qpos[0] < terrain.end + 1:
            record_loads(self.physics, self.course_feet, self.course_surfaces,
                         terrain.sections, self.course_contacts)
        clear = self.course_exit.cleared(d)
        if clear and self.course_exit_s is None:
            self.course_exit_s = float(d.time)
        if self.retention_training:
            if not clear:
                self.clear_since_s = None
            elif self.clear_since_s is None:
                self.clear_since_s = float(d.time)
            elif d.time - self.clear_since_s >= 3. - 1e-9:
                self.exit_dwell_complete = True

    def _advance(self, action):
        """Hold the current decision until its final tick or the first stop."""
        from src.reference.alip import ControlInfeasible

        reason = None
        failure = None
        yaw_rate_integral = 0.0
        issued_yaw = issued_forward = issued_feedforward = None
        self.decision_peak_tilt = self.decision_peak_lateral = self.decision_peak_yaw = 0.
        # Only a video continuation can begin partway through the previous action.
        partial = self.physics_steps % self.action_repeat if self._video_runout else 0
        for _ in range(partial, self.action_repeat):
            try:
                q, dq, qd, dqd, stance = self._reference()
            except ControlInfeasible as exc:
                if (
                    not np.isfinite(self.physics.d.qpos).all()
                    or not np.isfinite(self.physics.d.qvel).all()
                ):
                    raise FloatingPointError("Non-finite state during IK failure") from exc
                reason, failure = "control_infeasible", str(exc)
                break
            torque, names, offset, yaw_rate = self._motor_effort(action, q, dq, qd, dqd, stance)
            if self.support_damping is not None:
                qvel_before = self.physics.d.qvel.copy()
            try:
                self.physics.step(torque, names)
            except MotorSpeedLimit as exc:
                reason, failure = "motor_speed_limit", str(exc)
                break
            if self.support_damping is not None:
                self.support_damping.observe(self.physics.d, qvel_before)
            if self.symmetric_speed:
                yaw_rate_integral += yaw_rate ** 2 * float(self.physics.m.opt.timestep)
            if self.track_course:
                self._track_traversal()
            self.physics_steps += 1
            if self.speed_task:
                issued_yaw = offset
                issued_forward = self.forward_offset
                issued_feedforward = self.forward_feedforward_used
            if self.whole_body_yaw is not None and self.whole_body_yaw.active:
                self.yaw_clip_events += self.whole_body_yaw.last["torque_limit_events"]
            self.drive_limit_ticks += int(np.count_nonzero(
                np.abs(self.physics.motor_torques()) >= self.speed_envelope.torque_limits - 1e-9
            ))
            # A 50 Hz endpoint can miss a yaw peak between policy decisions.
            self.decision_peak_yaw = max(self.decision_peak_yaw, abs(self._heading_error()))
            self.max_physics_heading_rad = max(
                self.max_physics_heading_rad, self.decision_peak_yaw
            )
            reason = self._reason()
            if self._video_runout and reason in ("heading_boundary", "lateral_boundary"):
                reason = None
            if reason:
                break
        if not partial:
            self.steps += 1
        if not reason and self.exit_dwell_complete:
            reason = "exit_dwell"
        if not reason and self.steps >= self.max_steps:
            reason = "time_limit"
        self.termination = reason is not None
        self.truncated = reason in ("time_limit", "exit_dwell")
        self.last_action = action.copy()
        return reason, failure, yaw_rate_integral, (issued_yaw, issued_forward, issued_feedforward)

    def _reward(self, action, previous_action, previous_heading, metrics: StepMetrics):
        """Compute the ordered reward terms for the elapsed decision interval."""
        dt = metrics.dt
        period = self.gait.duration
        velocity_error, filtered_error = metrics.velocity_error, metrics.filtered_error
        heading_error = metrics.heading_error
        d = self.physics.d
        heading_rate = None
        reward_velocity_error = velocity_error
        reward_filtered_error = filtered_error
        if self.symmetric_speed:
            # Align reward targets with the commanded ramp and the measurement filter.
            reward_velocity_error = velocity_error.copy()
            reward_filtered_error = filtered_error.copy()
            reward_velocity_error[0] = d.qvel[0] - self.desired_velocity[0] * min(
                float(d.time) / SPEED_STARTUP_SECONDS, 1.0
            )
            reward_filtered_error[0] = self.filtered_velocity[0] - _filtered_speed_target(
                self.desired_velocity[0], float(d.time), 2 * period
            )
        weights = self.reward_weights
        components = dict(
            progress=weights["progress"] * metrics.progress,
            survival=dt * weights["survival"],
            forward_velocity=-dt * weights["forward_velocity"] * reward_velocity_error[0] ** 2,
            lateral_velocity=-dt * weights["lateral_velocity"] * velocity_error[1] ** 2,
            tracking=dt
            * weights["tracking"]
            * np.exp(-np.sum((reward_filtered_error / weights["velocity_scale"]) ** 2)),
            tilt=-dt * weights["tilt"] * metrics.tilt**2,
            lateral_position=-dt * weights["lateral_position"] * metrics.lateral**2,
            action=-dt * weights["action"] * np.mean((action / self.action_limit) ** 2),
            action_change=-dt
            * weights["action_change"]
            * np.mean(((action - previous_action) / self.action_limit) ** 2),
            terminal=0.0,
        )
        if self.symmetric_speed:
            # A narrow exponential loses its signal far from the commanded speed.
            components["filtered_forward_velocity"] = (
                -dt * weights["filtered_forward_velocity"] * reward_filtered_error[0] ** 2
            )
        if self.speed_task:
            # Wrapped finite differences measure world yaw rate, not body angular velocity.
            delta = heading_error - previous_heading
            heading_rate = float(np.arctan2(np.sin(delta), np.cos(delta)) / dt) if dt else 0.0
            predicted = heading_error + weights["heading_prediction_seconds"] * heading_rate
            predicted = np.arctan2(np.sin(predicted), np.cos(predicted))
            scale = weights["heading_scale"]
            components["heading"] = dt * weights["heading"] * np.exp(
                -(heading_error / scale) ** 2
            )
            components["heading_prediction"] = dt * weights["heading_prediction"] * np.exp(
                -(predicted / scale) ** 2
            )
        if self.symmetric_speed:
            # Dense costs retain a recovery signal outside the narrow heading bonuses.
            components["heading_error"] = -dt * weights["heading_error"] * heading_error**2
            components["predicted_heading_error"] = (
                -dt * weights["predicted_heading_error"] * predicted**2
            )
            components["yaw_rate"] = -weights["yaw_rate"] * metrics.yaw_rate_integral
        if metrics.reason in ("fall", "lateral_boundary", "control_infeasible", "heading_boundary",
                      "motor_speed_limit"):
            components["terminal"] = -weights["failure"]
        elif metrics.reason == "goal_reached":
            components["terminal"] = weights["goal_bonus"]
        if self.retention_training:
            components["heading_peak"] = -dt * (self.decision_peak_yaw / .2) ** 4
        return components, heading_rate

    def step(self, action):
        """Advance one decision and return the observation, reward and stop flag."""
        action = self._prepare_action(action)
        previous_action = self.last_action.copy()
        previous_time = float(self.physics.d.time)
        previous_xy = self.physics.d.qpos[:2].copy()
        previous_heading = self._heading_error() if self.speed_task else None
        reason, failure, yaw_rate_integral, issued = self._advance(action)
        d = self.physics.d
        dt = float(d.time - previous_time)
        tilt = float(np.arccos(np.clip(1 - 2 * np.sum(d.qpos[4:6] ** 2), -1, 1)))
        progress = float(d.qpos[0] - previous_xy[0])
        lateral = float(d.qpos[1] - self.initial_xyz[1])
        velocity_error = d.qvel[:2] - self.desired_velocity
        period = self.gait.duration
        if dt > 0:
            interval_velocity = (d.qpos[:2] - previous_xy) / dt
            self.filtered_velocity += -np.expm1(-dt / (2 * period)) * (
                interval_velocity - self.filtered_velocity
            )
        filtered_error = self.filtered_velocity - self.desired_velocity
        heading_error = self._heading_error()
        metrics = StepMetrics(
            dt, progress, tilt, lateral, velocity_error, filtered_error, heading_error,
            yaw_rate_integral, reason, failure,
        )
        components, heading_rate = self._reward(action, previous_action, previous_heading, metrics)
        reward = float(sum(components.values()))
        if self.terrain_task:
            self.terrain_contact_steps += int(
                any(
                    self.physics.m.geom_group[c.geom1] == 5
                    or self.physics.m.geom_group[c.geom2] == 5
                    for c in d.contact
                )
            )
        self.last_info = metrics.report(self, action, components, heading_rate, issued)
        return self._state(), reward, self.termination

    def contact_report(self) -> dict:
        """Account separately for preparation, whose clock was reset before walking."""
        if self._video_runout or self.physics.contact_audit is None:
            raise ValueError("Contact reports require an audited, scored rollout")
        preparation = self.startup["steps"] if self.startup else 0
        return self.physics.contact_audit.report(self.physics.d, preparation, self.physics_steps)

    def reset(self):
        self._video_runout = False
        self.termination = self.truncated = False
        self.steps = self.physics_steps = 0
        self.last_info = {}
        if self.whole_body_yaw is not None:
            self.whole_body_yaw.reset()
        self.last_action[:] = 0
        if self.speed_task:
            self.reference_action[:] = 0
        self.stance = 0
        self.stance_start_time = 0.0
        self.pd.torque_limit_events = 0
        self.yaw_clip_events = self.drive_limit_ticks = 0
        self.decision_peak_tilt = self.decision_peak_lateral = self.decision_peak_yaw = 0.
        self.target_limit_events = 0
        self.cycle_count = 0
        self.cycle_velocity[:] = 0
        self.terrain_contact_steps = 0
        self.physics.initialize(qpos_initial_filename=self.qpos_file or "")
        self.course_contacts = {}
        self.course_exit_s = self.clear_since_s = None
        self.exit_dwell_complete = False
        self.track_course = self.combined and self.physics.terrain.end > 0
        if self.track_course:
            model = self.physics.m
            self.course_feet = FootContactLoads(model)
            self.course_surfaces = set(np.flatnonzero(model.geom_group == 5))
            self.course_exit = ExitPlane(model, self.physics.terrain.end)
        self.speed_envelope.reset()
        self.startup = None
        if self.reference == "fourier":
            from src.reference.startup import prepare_fourier

            self.startup = prepare_fourier(self.physics, self.speed_envelope,
                                           self.pd.limit_torque)
        self.physics.positive_work_j = self.physics.negative_work_j = 0.0
        if self.support_damping is not None:
            self.support_damping.reset()
        if self.initial_velocity_noise:
            self.physics.d.qvel[:2] += self.rng.normal(0, self.initial_velocity_noise, 2)
            mujoco.mj_forward(self.physics.m, self.physics.d)
        self.initial_xyz = self.physics.d.qpos[:3].copy()
        self.filtered_velocity = self.physics.d.qvel[:2].copy()
        self.cycle_start_xy = self.physics.d.qpos[:2].copy()
        self.cycle_start_time = float(self.physics.d.time)
        if self.reference == "custom":
            self.gait.reset(self.walking_state())
        elif self.reference == "alip":
            self.gait.initialize()
            self.gait.controller.enable_effective_torque_limits = True
        else:
            self.gait.initialize(
                *[
                    np.asarray(self.config[k])
                    for k in (
                        "fourier_coefficients",
                        "initial_target_position",
                        "initial_target_velocity",
                    )
                ],
                modified_base_motion=True,
                straight_com_height_min_m=self.config.get("straight_com_height_min_m"),
            )
        self._reference()
        self.max_physics_heading_rad = abs(self._heading_error())
        return self._state()
