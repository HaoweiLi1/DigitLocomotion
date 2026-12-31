"""Original ALIP/Fourier controllers under the shared frozen walking evaluation protocol."""

import math

import mujoco
import numpy as np

from src import robot
from src.control import Command, Correction
from src.control.recovery import LateralRecovery
from src.control.speed import HeadingSpeedFeedback
from src.learning.env import LocomotionEnv
from src.reference import METHOD_NAMES


def original_controller_settings(reference: str, task: dict) -> dict:
    """Share the speed study's evaluation conditions, preserving each original controller."""
    if (reference not in ("alip", "fourier", "alip-straight", "fourier-straight", "pdpi", "mpc")
            or task.get("reward_version") not in ("speed-v1", "speed-yaw-v1")
            or task.get("qpos_file") or not task.get("limit_torque", True)
            or (task.get("terrain_config") or {}).get("kind", "flat") != "flat"):
        raise ValueError(
            "Original-controller comparison requires the default torque-limited speed-v1 task "
            "on flat ground"
        )
    settings = dict(reference=reference, **{key: task[key] for key in (
        "max_steps", "action_repeat", "desired_velocity", "initial_velocity_noise",
    )})
    if "model_variation" in task:
        settings["model_variation"] = task["model_variation"]
    if reference in ("pdpi", "mpc"):
        if "path_feedback" in task:
            settings["path_feedback"] = task["path_feedback"]
        if "speed_schedule" in (task.get("control_config") or {}):
            from src.walking import method_config

            method = method_config(f"alip-{reference}")
            settings.update(control_config=method["control"], feedback_config=method["feedback"])
        elif "control_config" in task:
            settings["control_config"] = task["control_config"]
    return settings


class OriginalControllerEnv(LocomotionEnv):
    """Evaluate zero-residual native ALIP or balanced Fourier with common physical metrics.

    The original command frames, immediate velocity command and Fourier standing preparation
    remain unchanged. All methods use the speed study's 0.5 rad heading termination boundary.
    This adapter is evaluation-only; its filtered-v2 reward is not a cross-method objective.
    """

    def __init__(self, reference, *, max_steps=3000, action_repeat=40,
                 desired_velocity=(1.0, 0.0), initial_velocity_noise=0.02, seed=7,
                 control_config=None, model_variation=None, terrain_config=None):
        super().__init__(reference=reference, max_steps=max_steps, action_repeat=action_repeat,
                         desired_velocity=desired_velocity,
                         initial_velocity_noise=initial_velocity_noise,
                         seed=seed, task_mode="velocity", reward_version="filtered-v2",
                         control_config=control_config, model_variation=model_variation,
                         terrain_config=terrain_config)
        self.motor_names = [
            name for name in robot.MOTOR_NAMES
            if robot.digit_id(self.physics.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) >= 0
        ]
        self.motor_indices = [robot.MOTOR_NAMES.index(name) for name in self.motor_names]

    def _tracking_torque(self, q, dq, qd, dqd, stance):
        if self.reference == "fourier":
            return super()._tracking_torque(q, dq, qd, dqd, stance)
        # Native ALIP already supplies its tracking effort; applying outer PD here
        # would change the named controller rather than just adapt its evaluation.
        motors = np.array(self.gait.command.motors, copy=True)
        effort = motors["torque"] + motors["damping"] * (motors["velocity"] - dq)
        self.pd.torque_limit_events = int(self.gait.controller.torque_limit_events)
        return effort[self.motor_indices], self.motor_names

    def _reason(self):
        reason = super()._reason()
        if reason is None and abs(self._heading_error()) >= 0.5:
            return "heading_boundary"
        return reason

    def step(self, action):
        if np.any(np.asarray(action) != 0):
            raise ValueError("Original controller evaluation requires zero residual actions")
        result = super().step(action)
        if self.reference == "alip":
            self.last_info["torque_saturation_fraction"] = self.pd.torque_limit_events / max(
                1, self.physics_steps * len(self.motor_names)
            )
            if self.gait.native_yaw_control is not None and self.gait.native_yaw_control.activation:
                self.last_info["yaw_control"] = self.gait.native_yaw_control.last.copy()
        return result

    def effective_configuration(self):
        result = super().effective_configuration()
        result.update(method_name=METHOD_NAMES[self.reference],
                      heading_termination_radians=0.5, startup_ramp_seconds=0,
                      torque_source="native" if self.reference == "alip" else "outer_pd",
                      evaluation_only=True)
        if self.reference == "alip":
            result["pd"] = None
            result["torque_limits"] = robot.model_torque_limits(
                self.physics.m, self.motor_names,
                np.asarray(robot.TORQUE_LIMITS)[self.motor_indices],
            ).tolist()
        return result


class ClassicalControllerEnv(LocomotionEnv):
    """Speed-v1 task with hand feedback and optional constrained ALIP foot-placement MPC."""

    custom_feedback = False

    def __init__(self, reference, feedback_config=None, foot_planner=None, **kwargs):
        from src.paths import feedback_config as default_feedback

        if reference not in ("pdpi", "mpc"):
            raise ValueError("Classical speed controller must be pdpi or mpc")
        self.method = reference
        self.feedback_config = (default_feedback("classical")
                                if feedback_config is None else dict(feedback_config))
        self.antiwindup = self.feedback_config.pop("antiwindup", "legacy-v1")
        if self.antiwindup not in ("legacy-v1", "combined-v2"):
            raise ValueError("Unknown PI antiwindup mode")
        super().__init__(reference="alip", task_mode="velocity", reward_version="speed-v1",
                         action_limit=1., **kwargs)
        self.feedback = HeadingSpeedFeedback(self.feedback_config, self.control_dt)
        self.gait.controller.enable_mpc = reference == "mpc"
        self.custom_placement = foot_planner is not None
        if self.custom_placement:
            self.gait.controller.set_foot_planner(foot_planner)

    def reset(self):
        """Start each walk with zero speed integral, even when the policy is reused."""
        self.feedback.integral = 0.
        return super().reset()

    def effective_configuration(self):
        result = super().effective_configuration()
        result.update(method=self.method, method_name=METHOD_NAMES[self.method],
                      feedback_source="python" if self.custom_feedback else "built-in",
                      learned_parameters=False, mpc_horizon_steps=3 if self.method == "mpc" else 0,
                      mpc_replan_seconds=.02 if self.method == "mpc" else None)
        if not self.custom_feedback:
            result.update(hand_feedback=self.feedback_config, antiwindup=self.antiwindup)
        if self.custom_placement:
            result.update(foot_planner="python", mpc_horizon_steps=None)
        return result


class ScheduledGait:
    """Slew the forward command and interpolate the gait at each support exchange.

    The caller's forward command is the target. A standing start goes directly to the target
    up to the schedule's standing-start limit; after the settle time the applied command
    moves toward the target at the scheduled acceleration. `set_command` retargets a running
    episode, and `command_plan` lists (time s, target m/s) retargets applied in every episode.
    Hold statistics cover the time since the applied command reached its target.
    """

    def __init__(self, reference, *, desired_velocity, control_config, command_plan=(),
                 **kwargs):
        from copy import deepcopy
        from src.reference.schedule import SpeedSchedule

        extra = {"fourier-straight": ("step_reach_m",), "pdpi": ("swing_yaw_scale",),
                 "mpc": ("swing_yaw_scale",),
                 "alip": ("swing_yaw_scale", "yaw_damping_nm_s_per_rad", "yaw_limit_nm"),
                 }.get(reference, ())
        anchors = control_config["speed_schedule"].get("anchors")
        first = anchors[0] if isinstance(anchors, list) and anchors else None
        if reference != "alip" and isinstance(first, dict) and "yaw_limit_nm" in first:
            if "whole_body_yaw" not in control_config:
                raise ValueError("Scheduled yaw gains require the stance yaw moment")
            extra += ("yaw_damping_nm_s_per_rad", "yaw_limit_nm")
        if reference == "alip" and isinstance(first, dict) and "yaw_action_scale" in first:
            extra += ("yaw_action_scale",)
        if reference == "fourier-straight" and isinstance(first, dict):
            fields = ("stance_toe_damping_nm_s_per_rad", "min_step_width_m",
                      "touchdown_extension_s", "lift_arc_m", "landing_arc_m")
            extra += tuple(key for key in fields if key in first)
            if "touchdown_extension_s" in first and not control_config.get(
                "fourier_support_coordination"
            ):
                raise ValueError("Touchdown search requires coordinated Fourier-LIP")
        self.schedule = SpeedSchedule(control_config["speed_schedule"], extra)
        owned = {"time_step_period_", "zH_", "z_clearance_", "swing_toe_differential_rad"}
        if (owned & set(control_config["walking_parameters"])
                or "fourier_step_reach_m" in control_config
                or control_config.get("whole_body_yaw", {}).get("version", "stance-moment-v1")
                != "stance-moment-v1"
                or len(desired_velocity) != 2 or desired_velocity[1] != 0):
            raise ValueError(
                "A speed schedule owns the gait period, height, clearance, toe differential, "
                "reach and yaw scale, and requires a forward command and stance-moment yaw"
            )
        self.initial_target = self.schedule.checked(desired_velocity[0])
        self.command_plan = [(float(t), self.schedule.checked(v)) for t, v in command_plan]
        times = [t for t, _ in self.command_plan]
        if not np.isfinite(times).all() or times != sorted(times) or min(times, default=0) < 0:
            raise ValueError("Command plan times must be finite, nonnegative and ordered")
        self.start_speed = min(self.initial_target, self.schedule.standing_start_limit)
        point = self.schedule.at(self.start_speed)
        control = deepcopy(control_config)
        control.pop("push_response", None)
        control["walking_parameters"].update(
            time_step_period_=point["step_period_s"], zH_=point["com_height_m"],
            z_clearance_=point["foot_clearance_m"],
        )
        if reference == "fourier-straight":
            control["fourier_step_reach_m"] = point["step_reach_m"]
        else:
            control["walking_parameters"]["swing_toe_differential_rad"] = point[
                "swing_toe_differential_rad"
            ]
        super().__init__(reference, desired_velocity=[self.start_speed, 0.],
                         control_config=control, **kwargs)
        if "lateral_recovery" in self.schedule.config:
            if self.whole_body_yaw is None:
                raise ValueError("Lateral recovery requires the stance yaw moment")
            self.recovery = LateralRecovery(
                self.physics.m, reference, self.schedule.config["lateral_recovery"]
            )
        self.support_height = None
        response = control_config.get("push_response")
        self.landing_assist = response == "capture-landing"
        self.diagonal_damping = response in ("capture-yaw", "capture-landing", "capture-xy")
        if "push_response" in control_config:
            from src.control.support_height import SupportHeight

            if response not in ("capture", "capture-yaw", "capture-landing", "capture-xy"):
                raise ValueError(
                    "Expected push_response: capture, capture-yaw, capture-landing or capture-xy"
                )
            if self.method != "policy" or not self.recovery or not self.recovery.brake:
                raise ValueError("Push response requires a scheduled policy with lateral braking")
            self.control_config["push_response"] = response
            if response == "capture-xy":
                # One threshold for both axes. Other modes keep the original 1 m/s2 backward.
                trigger = self.recovery.config["trigger_m_s2"]
                self.support_height = SupportHeight(self.physics.m, trigger)
            else:
                self.support_height = SupportHeight(self.physics.m)
        feedback = (self.gait.tracking.config["speed_gain"] - 1 if self.gait.tracking is not None
                    else getattr(self, "feedback_config", {}).get("speed_feedforward_m_s", 0))
        if feedback:
            raise ValueError(
                "The speed schedule owns the forward feedforward: use speed_gain 1 or "
                "speed_feedforward_m_s 0 in the feedback configuration"
            )
        if self.reference == "fourier":
            self.gait.adjust_landing = self._fourier_landing

    def reset(self):
        self.desired_velocity[0] = self.start_speed
        self.command_target = self.initial_target
        self.slew_origin = (self.schedule.settle_s, self.start_speed)
        self.point = self.schedule.at(self.start_speed)
        self.step_period = self.point["step_period_s"]
        self.hold_start = self.hold_midpoint = None
        self.pending_commands = list(self.command_plan)
        if self.support_height is not None:
            self.support_height.reset()
            self.last_drop_m = 0.
        self.landing_damping = False
        if self.recovery:
            if self.recovery.active:
                self._set_capture(False)
            self.recovery.reset()
        return super().reset()

    def set_command(self, speed_m_s):
        """Retarget the forward command (m/s); the applied command slews from its value."""
        target = self.schedule.checked(speed_m_s)
        t = float(self.physics.d.time)
        self.slew_origin = (max(t, self.schedule.settle_s), self._command_at(t))
        self.command_target = target
        self.hold_start = self.hold_midpoint = None

    def _command_at(self, t):
        start, speed = self.slew_origin
        change = self.command_target - speed
        travel = self.schedule.acceleration * max(t - start, 0.)
        # The slack absorbs accumulated simulation-time rounding at the arrival step.
        if abs(change) <= travel + 1e-9:
            return self.command_target
        return speed + math.copysign(travel, change)

    def _apply_gait(self, speed):
        point = self.point = self.schedule.at(speed)
        self.step_period = point["step_period_s"]
        if self.whole_body_yaw is not None:
            self.whole_body_yaw.set_speed(speed)
            if (self.method == "policy" and self.recovery and self.recovery.active
                    and (self.recovery.limit_swing or self.recovery.stance_roll)):
                # The next swing has a full step to reach its landing target.
                self.gait.controller.capture_max_width_m = .6
            elif "yaw_limit_nm" in point and not (
                self.method == "pdpi" and self.recovery and self.recovery.active
            ):
                self.whole_body_yaw.set_gains(point["yaw_damping_nm_s_per_rad"],
                                              point["yaw_limit_nm"])
        if self.gait.tracking is not None:
            self.gait.tracking.feedforward_m_s = point["speed_feedforward_m_s"]
        else:
            self.speed_feedforward = point["speed_feedforward_m_s"]
        if self.reference == "fourier":
            self.gait.duration = self.step_period
            self.gait.touchdown_extension_s = point.get("touchdown_extension_s", 0.)
            self.pd.stance_toe_damping_nm_s_per_rad = point.get(
                "stance_toe_damping_nm_s_per_rad", 0.
            )
            balance = self.gait.balance
            balance.clearance = point["foot_clearance_m"]
            balance.min_step_width_m = point.get("min_step_width_m", .1)
            balance.lift_arc_m = point.get("lift_arc_m", 0.)
            balance.landing_arc_m = point.get("landing_arc_m", 0.)
            balance.step_reach_m = point["step_reach_m"]
            balance.height = point["com_height_m"]
            return
        c = self.gait.controller
        if self.gait.native_yaw_control is not None:
            self.gait.native_yaw_control.set_speed(speed)
            c.external_hip_yaw_weight = self.gait.native_yaw_control.activation
        c.step_period = self.step_period
        c.walking_height = point["com_height_m"]
        c.foot_clearance = point["foot_clearance_m"]
        c.swing_toe_differential_rad = point["swing_toe_differential_rad"]
        if self.method == "alip-straight":
            c.landing_offsets = [self.schedule.onset_phase, point["support_knee_offset_rad"],
                                 point["landing_toe_offset_rad"]]
        else:
            self.swing_yaw_scale = point["swing_yaw_scale"]
            self.yaw_action_scale = point.get("yaw_action_scale", 1.0)
        if self.mpc_forward_impact_scale is not None:
            u = 0.5 * self.step_period * math.sqrt(9.81 / c.walking_height)
            self.mpc_forward_impact_scale = u / math.tanh(u)

    def _shape_landing(self, elapsed, stance, qd, dqd):
        knee = self.point["support_knee_offset_rad"]
        toe = self.point["landing_toe_offset_rad"]
        if not knee and not toe:
            return
        onset = self.schedule.onset_phase
        u = min(1., max(0., (elapsed / self.step_period - onset) / (1. - onset)))
        blend = u * u * (3. - 2. * u)
        slope = 6. * u * (1. - u) / ((1. - onset) * self.step_period)
        support = 6 if stance == 1 else 0
        swing = 6 - support
        for index, offset in ((support + 3, knee), (swing + 4, toe), (swing + 5, -toe)):
            qd[index] += stance * offset * blend
            dqd[index] += stance * offset * slope

    def _fourier_landing(self, t, stance, qd, dqd):
        start = self.stance_start_time
        if stance != self.stance:
            self._apply_gait(self._command_at(t))
            start = t
        swing = 0 if stance == 1 else 6
        toe = stance * self.point["swing_toe_differential_rad"]
        qd[swing + 4] += toe
        qd[swing + 5] -= toe
        self._shape_landing(t - start, stance, qd, dqd)

    def _set_capture(self, active: bool) -> None:
        """Apply recovery placement and restore the scheduled gains on exit."""
        config = self.recovery.config
        if self.recovery.brake:
            self.whole_body_yaw.braking = config if active else None
        if self.method == "mpc":
            return
        if self.reference == "fourier":
            self.gait.balance.capture_max_width_m = config["max_width_m"] if active else 0.
        else:
            self.gait.controller.capture_min_width_m = config["min_width_m"] if active else 0.
        if self.method == "policy":
            if self.recovery.limit_swing:
                cap = config["first_max_width_m"] if active else .6
                self.gait.controller.capture_max_width_m = cap
            elif not self.recovery.stance_roll:
                return
        if self.reference == "alip":
            if active:
                self.whole_body_yaw.set_gains(config["yaw_damping_nm_s_per_rad"],
                                              config["yaw_limit_nm"])
            elif "yaw_limit_nm" in self.point:
                self.whole_body_yaw.set_gains(self.point["yaw_damping_nm_s_per_rad"],
                                              self.point["yaw_limit_nm"])
            else:
                yaw = self.whole_body_yaw.config
                self.whole_body_yaw.set_gains(yaw["kd_nm_s_per_rad"], yaw["limit_nm"])

    def _reference(self):
        if self.recovery and self.physics_steps:
            previous_mode = self.recovery.active
            active = self.recovery.update(self.physics.d, self.step_period, self.stance)
            if self.landing_assist:
                # Adding toe effort changes yaw authority. Preserve the original gains
                # when pressure assistance was already active at the first impact.
                if not active:
                    self.landing_damping = False
                elif self.recovery.repeated and not self.recovery.assist_roll:
                    self.recovery.assist_roll = True
                    self.landing_damping = True
            if active != previous_mode:
                self._set_capture(active)
        duration = self.schedule.height_transition_s
        if duration is not None:
            data = self.physics.d
            if self.stance == 0:
                # ALIP starts on the left and measures height above the toe pitch joint.
                toe_z = data.joint("left-toe-pitch").xanchor[2]
                self.start_height_m = data.subtree_com[0, 2] - toe_z
            if data.time <= duration + self.physics.m.opt.timestep:
                self.gait.controller.walking_height = self.schedule.start_height(
                    self.start_height_m, self.point["com_height_m"], data.time
                )
        if (self.support_height is not None
                and self.physics.d.time >= max(duration or 0., self.schedule.settle_s)):
            drop_m = self.support_height.update(self.physics.d, self.step_period)
            controller = self.gait.controller
            controller.walking_height = self.point["com_height_m"] - drop_m
            controller.height_rate_m_s = (self.last_drop_m - drop_m) / self.physics.m.opt.timestep
            self.last_drop_m = drop_m
        previous = self.stance
        q, dq, qd, dqd, stance = super()._reference()
        if self.reference != "fourier":
            t = float(self.physics.d.time)
            if stance != previous:
                self._apply_gait(self._command_at(t))
            if self.method != "alip-straight":
                self._shape_landing(t - self.stance_start_time, stance, qd, dqd)
                self.last_target = qd.copy()
        if self.diagonal_damping:
            # A backward impulse plus lateral momentum warrants immediate damping,
            # even when the swing leg needs no width cap. Apply after gait changes.
            damp = self.recovery.active and (
                self.recovery.limit_swing or self.recovery.stance_roll
                or self.support_height.request_m > 0
                or self.landing_damping
            )
            gains = self.recovery.config if damp else self.point
            self.whole_body_yaw.set_gains(gains["yaw_damping_nm_s_per_rad"],
                                          gains["yaw_limit_nm"])
        return q, dq, qd, dqd, stance

    def step(self, action):
        d = self.physics.d
        while self.pending_commands and d.time >= self.pending_commands[0][0] - 1e-9:
            self.set_command(self.pending_commands.pop(0)[1])
        applied = float(self.desired_velocity[0])
        if (self.hold_start is None and applied == self.command_target
                and d.time >= self.schedule.settle_s - 1e-9):
            self.hold_start = (float(d.time), float(d.qpos[0]))
            self.hold_start_work_j = self.physics.positive_work_j
        if (self.hold_start and self.hold_midpoint is None
                and d.time - self.hold_start[0] >= 30. - 1e-9):
            self.hold_midpoint = (float(d.time), float(d.qpos[0]))
        state, reward, done = super().step(action)
        elapsed = float(d.time) - self.hold_start[0] if self.hold_start else 0.
        late = float(d.time) - self.hold_midpoint[0] if self.hold_midpoint else 0.
        self.last_info.update(
            full_command_after_30s_mean_forward_speed=(
                (float(d.qpos[0]) - self.hold_midpoint[1]) / late if late else None
            ),
            applied_command_m_s=applied,
            command_target_m_s=self.command_target,
            full_command_seconds=elapsed,
            full_command_positive_work_j=(
                self.physics.positive_work_j - self.hold_start_work_j if self.hold_start else 0.
            ),
            full_command_mean_forward_speed=(
                (float(d.qpos[0]) - self.hold_start[1]) / elapsed if elapsed else None
            ),
        )
        command = self._command_at(float(d.time))
        if command != applied and not done:
            self.desired_velocity[0] = command
            state = self._state()
        return state, reward, done

    def effective_configuration(self):
        return {**super().effective_configuration(), "speed_schedule": self.schedule.config,
                "command_target_m_s": self.initial_target,
                "start_command_m_s": self.start_speed,
                "command_plan": [list(row) for row in self.command_plan]}


class ScheduledClassicalEnv(ScheduledGait, ClassicalControllerEnv):
    """Scheduled PDPI or MPC with its original speed feedback and placement planner."""


class PolicyControllerEnv(LocomotionEnv):
    """ALIP speed task whose yaw and forward-command corrections come from a policy."""

    method = "policy"

    def __init__(self, reference, **kwargs):
        if reference != "alip":
            raise ValueError("A scheduled policy task requires the ALIP reference")
        super().__init__(reference="alip", **kwargs)
        if not self.symmetric_speed:
            raise ValueError("A scheduled policy task requires a symmetric speed reward version")
        if self.whole_body_yaw is None:
            raise ValueError("A scheduled policy task requires the stance yaw moment")


class ScheduledPolicyEnv(ScheduledGait, PolicyControllerEnv):
    """Scheduled ALIP gait with learned yaw and forward-command corrections."""


def policy_env(**task) -> LocomotionEnv:
    """Create the learning task; a speed schedule in its controller selects the scheduled gait."""
    if "speed_schedule" in (task.get("control_config") or {}):
        return ScheduledPolicyEnv(task.pop("reference", "alip"), **task)
    if "command_plan" in task:
        raise ValueError("A command plan requires a speed schedule")
    return LocomotionEnv(**task)


class StraightControllerEnv(OriginalControllerEnv):
    """Corrected reference controllers with native ALIP effort and zero learned residuals."""

    custom_feedback = False

    def __init__(self, reference, tracking_config=None, **kwargs):
        from src.paths import feedback_config as default_feedback
        from src.control.straight import StraightLineFeedback

        self.method = reference
        reference = reference.removesuffix("-straight")
        super().__init__(reference, **kwargs)
        config = (default_feedback(f"straight_{reference}")
                  if tracking_config is None else tracking_config)
        self.gait.tracking = StraightLineFeedback(config)
        if reference == "alip":
            self.gait.velocity_frame = "world"
        else:
            self.gait.duration = self.control_config["walking_parameters"]["time_step_period_"]

    def effective_configuration(self):
        result = super().effective_configuration()
        result.update(method=self.method, method_name=METHOD_NAMES[self.method],
                      controller_version="straight-v1",
                      feedback_source="python" if self.custom_feedback else "built-in",
                      tracking=self.gait.tracking.config,
                      startup_ramp_seconds=self.gait.tracking.config["ramp_seconds"],
                      learned_parameters=False)
        if self.custom_feedback:
            replaced = {"speed_gain", "speed_kp", "speed_ki_per_s", "heading_kp", "heading_kd_s"}
            result["tracking"] = {k: v for k, v in result["tracking"].items() if k not in replaced}
        if self.reference == "alip" and self.gait.native_yaw_control is not None:
            control = self.gait.native_yaw_control
            result.update(controller_version="native-contact-heading-v1",
                          native_yaw_control={**control.config, "activation": control.activation},
                          max_native_hip_target_rad=.04)
        if self.reference == "fourier":
            result["controller_version"] = (
                "fourier-coordinated-v1" if self.gait.coordinated_support else "fourier-straight-v2"
            )
            parameters = self.control_config["walking_parameters"]
            result["fourier"] = dict(
                trajectory="phase-harmonic", step_period=self.gait.duration,
                com_height=parameters["zH_"], clearance=parameters["z_clearance_"],
                step_width=parameters["step_width_"],
                com_height_min_m=(None if self.gait.coordinated_support
                                  else self.config["straight_com_height_min_m"]),
                stance_orientation="commanded",
                support_coordination=self.gait.coordinated_support,
                height_objective=(
                    "smooth-start-to-constant"
                    if self.control_config.get("fourier_height_transition_seconds", 0.0)
                    else "constant" if self.gait.coordinated_support else "interval"
                ),
                height_transition_seconds=self.control_config.get(
                    "fourier_height_transition_seconds", 0.0
                ),
                nominal_joint_coefficients_used=False,
            )
            result["velocity_command_frame"] = "world"
            if "fourier_step_reach_m" in self.control_config:
                result["fourier"]["step_reach_m"] = self.control_config["fourier_step_reach_m"]
        return result


class ScheduledStraightEnv(ScheduledGait, StraightControllerEnv):
    """Scheduled ALIP-FB or Fourier-LIP with the method's world-frame feedback."""


def make_baseline(reference: str, **kwargs) -> LocomotionEnv:
    """Create an explicitly named original or hand-designed controller evaluation task."""
    control = kwargs.get("control_config") or {}
    if "speed_schedule" in control:
        if reference in ("pdpi", "mpc"):
            return ScheduledClassicalEnv(reference, **kwargs)
        if reference in ("alip-straight", "fourier-straight"):
            return ScheduledStraightEnv(reference, **kwargs)
        raise ValueError("A speed schedule requires ALIP-FB, Fourier-LIP, PDPI or MPC")
    if "command_plan" in kwargs:
        raise ValueError("A command plan requires a speed schedule")
    if reference in ("alip-straight", "fourier-straight"):
        return StraightControllerEnv(reference, **kwargs)
    cls = ClassicalControllerEnv if reference in ("pdpi", "mpc") else OriginalControllerEnv
    return cls(reference, **kwargs)


def baseline_policy(env: LocomotionEnv, controller=None):
    """Create a fresh evaluation policy, resetting PI state at each episode boundary."""
    env.custom_feedback = controller is not None
    if controller is not None:
        def feedback_action(_):
            """Apply physical corrections at the policy rate on the selected gait."""
            state = env.walking_state()
            if hasattr(controller, "reset") and env.physics_steps == 0:
                controller.reset(state)
            correction = controller(state, Command(*env.desired_velocity))
            if not isinstance(correction, Correction):
                raise TypeError("controller must return a Correction")
            if not np.isfinite([correction.yaw, correction.forward]).all():
                raise ValueError("Controller corrections must be finite")
            env.requested_correction = correction
            if isinstance(env, ClassicalControllerEnv):
                yaw = state.stance * correction.yaw / .04
                return np.clip([yaw, -yaw, correction.forward / .8], -1, 1)
            env.gait.tracking.correction = correction
            return np.zeros(env.action_dim)

        return feedback_action

    if isinstance(env, ClassicalControllerEnv):
        feedback = env.feedback
        if env.antiwindup == "legacy-v1":
            return feedback

        def combined(state):
            return feedback(state, scheduled_offset=env.speed_feedforward)

        return combined
    return lambda state: np.zeros(env.action_dim)
