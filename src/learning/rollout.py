"""Shared episode metrics and policy rollouts in physical simulation time."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepMetrics:
    """Measurements shared by the reward and episode report for one control decision."""

    dt: float
    progress: float
    tilt: float
    lateral: float
    velocity_error: np.ndarray
    filtered_error: np.ndarray
    heading_error: float
    yaw_rate_integral: float
    reason: str | None
    failure: str | None

    def report(self, env, action, components, heading_rate, issued) -> dict:
        """Collect measured motion, costs and the active task's diagnostics."""
        d = env.physics.d
        info = dict(
            termination_reason=self.reason,
            terminated=env.termination and not env.truncated,
            truncated=env.truncated,
            steps=env.steps,
            physics_steps=env.physics_steps,
            simulation_time=float(d.time),
            control_dt=env.control_dt,
            reference=env.reference,
            task_mode=env.task_mode,
            reward_version=env.reward_version,
            elapsed_step_seconds=self.dt,
            velocity_error=self.velocity_error.tolist(),
            filtered_velocity=env.filtered_velocity.tolist(),
            filtered_velocity_error=self.filtered_error.tolist(),
            cycle_velocity=env.cycle_velocity.tolist(),
            cycle_count=env.cycle_count,
            forward_distance=float(d.qpos[0] - env.initial_xyz[0]),
            lateral_offset=self.lateral,
            base_z=float(d.qpos[2]),
            tilt=self.tilt,
            heading_error=self.heading_error,
            max_physics_heading_rad=env.max_physics_heading_rad,
            torque_limit_events=env.pd.torque_limit_events,
            stance_yaw_clip_events=env.yaw_clip_events,
            applied_torque_limit_fraction=env.drive_limit_ticks
            / max(1, env.physics_steps * len(env.physics.motor_names)),
            torque_saturation_fraction=env.pd.torque_limit_events
            / max(1, env.physics_steps * 12),
            target_limit_events=env.target_limit_events,
            target_limit_fraction=env.target_limit_events / max(1, env.physics_steps * 12),
            reward_components={k: float(v) for k, v in components.items()},
            control_failure=self.failure,
            peak_motor_speed_rad_s=dict(zip(
                env.physics.motor_names, env.physics.peak_motor_speed.tolist()
            )),
            speed_braking_steps=env.speed_envelope.braking_steps,
            positive_joint_work_j=env.physics.positive_work_j,
            negative_joint_work_j=env.physics.negative_work_j,
            # A Python float: episode records enter weights-only training snapshots.
            mechanical_cost_of_transport=(
                float(env.physics.positive_work_j / (
                    env.mass_kg * abs(env.physics.m.opt.gravity[2])
                    * (d.qpos[0] - env.initial_xyz[0])
                ))
                if d.qpos[0] > env.initial_xyz[0] else None
            ),
            action_max_abs=float(np.max(abs(action))),
            startup=env.startup,
        )
        if hasattr(env, "requested_correction"):
            info["requested_forward_m_s"] = float(env.requested_correction.forward)
            info["requested_yaw_rad"] = float(env.requested_correction.yaw)
        self._task_fields(info, env, action, heading_rate, issued)
        return info

    def _task_fields(self, info, env, action, heading_rate, issued):
        """Add only fields that apply to this task and controller."""
        d = env.physics.d
        issued_yaw, issued_forward, issued_feedforward = issued
        if env.terrain_task:
            terrain = env.physics.terrain
            import mujoco

            from src import robot as utils

            feet = [
                utils.digit_id(env.physics.m, mujoco.mjtObj.mjOBJ_BODY, side + "-toe-roll")
                for side in ("left", "right")
            ]
            info.update(
                terrain=terrain.config,
                terrain_end=terrain.end,
                terrain_end_crossed=bool(
                    not terrain.flat and min(d.qpos[0], *d.xpos[feet, 0]) > terrain.end
                ),
                ground_height=float(terrain.height(d.qpos[:2])),
                terrain_contact_steps=env.terrain_contact_steps,
            )
        if env.path_feedback is not None:
            info["reference_velocity_world"] = env.reference_velocity.tolist()
        if env.speed_task:
            info["heading_rate_radians_per_second"] = heading_rate
            # Legacy fields are raw requests. Report the last committed reference separately.
            info.update(
                issued_hip_yaw_offset_rad=None if issued_yaw is None else issued_yaw.tolist(),
                combined_forward_offset_m_s=issued_forward,
                issued_forward_residual_m_s=(
                    None if issued_forward is None else issued_forward - issued_feedforward
                ),
            )
            if env.hip_knee:
                info["joint_residual_radians"] = (0.04 * action).tolist()
                info["forward_command_correction_m_s"] = 0.0
            else:
                joints = env.reference_action[:2]
                if env.combined:
                    joints = np.concatenate((joints, action[2:]))
                info["joint_residual_radians"] = (0.04 * joints).tolist()
                info["forward_command_correction_m_s"] = float(
                    0.8 * env.reference_action[2]
                )
        if env.whole_body_yaw is not None and env.whole_body_yaw.active:
            info["whole_body_yaw"] = env.whole_body_yaw.last.copy()
        if env.symmetric_speed:
            info["yaw_rate_squared_integral_rad2_per_s"] = self.yaw_rate_integral
        if env.reach_saturation:
            info["reach_saturation_steps"] = int(
                env.gait.controller.reach_saturation_steps if env.reference == "alip"
                else env.gait.balance.reach_saturation_steps
            )
        if env._video_runout:
            info["unscored_video"] = True


class EpisodeMetrics:
    """Accumulate the existing CLI metrics once per control decision.

    Errors are time-weighted except cycle errors, which give complete gait cycles equal weight.
    Tilt is in radians; velocity and displacement use the task's documented coordinate frames.
    """

    def __init__(self, desired_velocity, action_limit: float, horizon_steps: int | None = None):
        self.desired_velocity = np.asarray(desired_velocity, dtype=float)
        self.action_limit = action_limit
        self.score = self.duration = self.max_tilt = self.max_lateral = 0.0
        self.bound_count = self.action_count = self.last_cycle = 0
        self.velocity_error_integral = np.zeros(2)
        self.filtered_error_integral = np.zeros(2)
        self.reward_totals = {}
        self.cycle_speeds = []
        self.cycle_targets = []
        if horizon_steps is not None and horizon_steps <= 0:
            raise ValueError("Positive decision horizon required for half-episode metrics")
        self.horizon_steps = horizon_steps
        self.half_duration = np.zeros(2)
        self.half_distance = np.zeros(2)
        self.last_distance = 0.0
        self.max_heading = None
        self.peak_correction = {}
        self.window_duration = np.zeros(3)
        self.window_error_integral = np.zeros((3, 2))
        self.window_cycle_count = np.zeros(3, dtype=int)
        self.window_cycle_error = np.zeros((3, 2))

    def add(self, action, reward: float, info: Mapping) -> None:
        """Record one applied action and its elapsed time, reward and task diagnostics."""
        self.bound_count += int(np.count_nonzero(abs(action) >= 0.98 * self.action_limit))
        self.action_count += len(action)
        dt = info["elapsed_step_seconds"]
        previous_duration = self.duration
        self.duration += dt
        for index, (start, end) in enumerate(((0., 2.), (2., 5.), (5., np.inf))):
            overlap = max(0., min(self.duration, end) - max(previous_duration, start))
            self.window_duration[index] += overlap
            self.window_error_integral[index] += overlap * np.square(info["velocity_error"])
        self.velocity_error_integral += dt * np.square(info["velocity_error"])
        self.filtered_error_integral += dt * np.square(info["filtered_velocity_error"])
        self.max_lateral = max(self.max_lateral, abs(info["lateral_offset"]))
        self.max_tilt = max(self.max_tilt, info["tilt"])
        self.score += reward
        for key in ("requested_forward_m_s", "requested_yaw_rad"):
            if key in info:
                self.peak_correction[key] = max(self.peak_correction.get(key, 0.), abs(info[key]))
        if "heading_error" in info:
            self.max_heading = max(self.max_heading or 0.0, abs(info["heading_error"]))
        if self.horizon_steps is not None:
            half = int(info["steps"] > self.horizon_steps // 2)
            self.half_duration[half] += dt
            self.half_distance[half] += info["forward_distance"] - self.last_distance
            self.last_distance = info["forward_distance"]
        for key, value in info["reward_components"].items():
            self.reward_totals[key] = self.reward_totals.get(key, 0.0) + value
        if info["cycle_count"] > self.last_cycle:
            self.cycle_speeds.append(info["cycle_velocity"])
            self.last_cycle = info["cycle_count"]
            window = int(np.searchsorted([2., 5.], self.duration, side="left"))
            self.window_cycle_count[window] += 1
            target = self.desired_velocity
            if "applied_command_m_s" in info:
                target = [info["applied_command_m_s"], self.desired_velocity[1]]
                self.cycle_targets.append(target)
            self.window_cycle_error[window] += np.square(np.asarray(info["cycle_velocity"]) - target)

    def finish(self, info: Mapping) -> dict:
        """Return the episode record fields shared by training and frozen evaluation."""
        windows = {"peak_abs_" + k: v for k, v in self.peak_correction.items()}
        if self.horizon_steps is not None:
            for half, name in enumerate(("first", "second")):
                duration = float(self.half_duration[half])
                windows[f"{name}_half_duration_seconds"] = duration
                windows[f"{name}_half_mean_forward_speed"] = (
                    float(self.half_distance[half] / duration) if duration else None
                )
            windows["half_split_step"] = self.horizon_steps // 2
        if self.max_heading is not None:
            windows["max_heading_error_radians"] = self.max_heading
        diagnostics = []
        cycle_error = self.window_cycle_error.sum(axis=0)
        for index, name in enumerate(("0-2s", "2-5s", "5s-end")):
            duration = float(self.window_duration[index])
            cycles = int(self.window_cycle_count[index])
            diagnostics.append(dict(
                window=name, duration_seconds=duration, complete_cycle_samples=cycles,
                velocity_rmse=(np.sqrt(self.window_error_integral[index] / duration).tolist()
                               if duration else None),
                squared_error_fraction=np.divide(
                    self.window_error_integral[index], self.velocity_error_integral,
                    out=np.zeros(2), where=self.velocity_error_integral > 0,
                ).tolist(),
                cycle_velocity_rmse=(np.sqrt(self.window_cycle_error[index] / cycles).tolist()
                                     if cycles else None),
                cycle_squared_error_fraction=np.divide(
                    self.window_cycle_error[index], cycle_error, out=np.zeros(2),
                    where=cycle_error > 0,
                ).tolist(),
            ))
        return dict(
            score=float(self.score),
            **info,
            max_tilt=self.max_tilt,
            duration_seconds=self.duration,
            mean_forward_speed=info["forward_distance"] / self.duration if self.duration else 0.0,
            velocity_rmse=np.sqrt(
                self.velocity_error_integral / max(self.duration, 1e-12)
            ).tolist(),
            filtered_velocity_rmse=np.sqrt(
                self.filtered_error_integral / max(self.duration, 1e-12)
            ).tolist(),
            cycle_mean_velocity=np.mean(self.cycle_speeds, axis=0).tolist()
            if self.cycle_speeds
            else None,
            cycle_velocity_rmse=np.sqrt(
                np.mean(np.square(np.asarray(self.cycle_speeds) - (self.cycle_targets or self.desired_velocity)), axis=0)
            ).tolist()
            if self.cycle_speeds
            else None,
            max_lateral_offset=self.max_lateral,
            action_bound_fraction=self.bound_count / self.action_count,
            reward_totals=self.reward_totals,
            rmse_decomposition=dict(
                version="time-and-cycle-windows-v1", windows=diagnostics,
                cycle_window_rule="Complete cycle samples assigned by scored elapsed end time",
                full_horizon_gates_unchanged=True,
            ),
            **windows,
        )


def run_episode(env, policy: Callable[[np.ndarray], np.ndarray], *, on_step=None) -> dict:
    """Reset and run one core task episode with an observation-to-task-action policy.

    The caller owns the environment and policy. This runner performs no learning and propagates
    unexpected errors; classified physical/task failures remain in the returned episode record.
    """
    state, done = env.reset(), False
    metrics = EpisodeMetrics(env.desired_velocity, env.action_limit, env.max_steps)
    while not done:
        action = np.asarray(policy(state), dtype=np.float64)
        state, reward, done = env.step(action)
        metrics.add(action, reward, env.last_info)
        if on_step is not None:
            on_step()
    return metrics.finish(env.last_info)
