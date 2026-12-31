"""World-frame straight walking feedback, independent of RL observations and actions."""

import numpy as np

from src.robot import quaternion_to_euler
from src.control.speed import heading_squash_range, heading_squash_weight


class StraightLineFeedback:
    """Generate a world velocity command and a stance-independent hip-yaw correction in radians.

    Call at each physics step. Velocity filtering and PI integration run at the configured
    sample interval; the gait applies the stance sign to the yaw correction. Reset between
    episodes. Inputs are MuJoCo free-base position, quaternion (wxyz), and body angular rate.
    """

    def __init__(self, config: dict):
        required = {
            "sample_seconds", "ramp_seconds", "filter_seconds", "speed_gain", "speed_kp",
            "speed_ki_per_s", "speed_correction_limit", "heading_kp", "heading_kd_s",
            "yaw_limit_rad", "lateral_kp", "lateral_kv", "lateral_limit_m_s",
        }
        optional = "heading_squash_speed_range_m_s"
        numeric = [value for key, value in config.items() if key != optional]
        if (set(config) - {"lateral_ki_per_s", optional} != required
                or not np.isfinite(numeric).all()):
            raise ValueError("Expected all finite straight-walking feedback parameters")
        if min(numeric) < 0 or min(config[k] for k in (
            "sample_seconds", "ramp_seconds", "filter_seconds"
        )) <= 0:
            raise ValueError("Feedback gains must be nonnegative and time intervals positive")
        self.config = dict(config)
        self.squash_range = heading_squash_range(config.get(optional))
        if self.squash_range is not None and config["yaw_limit_rad"] <= 0:
            raise ValueError("Heading squash requires a positive yaw limit")
        self.reset()

    def reset(self):
        self.feedforward_m_s = 0.0  # Scheduled forward-command offset, set by the gait owner.
        self.correction = None
        self.sample_time = None
        self.integral = 0.0
        self.lateral_integral = 0.0

    def update(self, time_s, qpos, qvel, desired_velocity):
        """Return (world velocity [m/s, m/s], yaw correction [rad]) without mutating inputs."""
        desired = np.asarray(desired_velocity, dtype=float)
        if desired.shape != (2,) or not np.isfinite(desired).all() or desired[1] != 0:
            raise ValueError("Straight walking requires a finite forward command and zero vy")
        c = self.config
        if self.sample_time is None:
            self.sample_time = float(time_s)
            self.origin_y = float(qpos[1])
            self.sample_xy = np.array(qpos[:2], copy=True)
            self.velocity = np.array(qvel[:2], copy=True)
        dt = time_s - self.sample_time
        if dt < -1e-10:
            raise ValueError("Reset straight feedback before restarting simulation time")
        if dt >= c["sample_seconds"] - 1e-10:
            measured = (qpos[:2] - self.sample_xy) / dt
            self.velocity += -np.expm1(-dt / c["filter_seconds"]) * (measured - self.velocity)
            self.sample_xy = np.array(qpos[:2], copy=True)
            self.sample_time = float(time_s)
            if self.correction is None:
                error = desired[0] - self.velocity[0]
                increment = c["speed_ki_per_s"] * dt * error if time_s >= c["ramp_seconds"] else 0.0
                base = ((c["speed_gain"] - 1) * desired[0] + self.feedforward_m_s
                        + c["speed_kp"] * error)
                candidate = base + self.integral + increment
                if abs(candidate) <= c["speed_correction_limit"] or candidate * increment < 0:
                    self.integral += increment
            lateral = qpos[1] - self.origin_y
            increment = c.get("lateral_ki_per_s", 0.0) * dt * lateral
            candidate = (c["lateral_kp"] * lateral + c["lateral_kv"] * self.velocity[1]
                         + self.lateral_integral + increment)
            if abs(candidate) <= c["lateral_limit_m_s"] or candidate * increment < 0:
                self.lateral_integral += increment
        if self.correction is None:
            error = desired[0] - self.velocity[0]
            forward = ((c["speed_gain"] - 1) * desired[0] + self.feedforward_m_s
                       + c["speed_kp"] * error + self.integral)
            roll, pitch, yaw = quaternion_to_euler(*qpos[3:7])
            yaw_rate = (np.sin(roll) * qvel[4] + np.cos(roll) * qvel[5]) / np.cos(pitch)
            raw_yaw = c["heading_kp"] * yaw + c["heading_kd_s"] * yaw_rate
        else:
            forward = self.feedforward_m_s + self.correction.forward
            raw_yaw = self.correction.yaw
        limit = c["speed_correction_limit"]
        correction = np.clip(forward, -limit, limit)
        command = np.array([
            (desired[0] + correction) * min(time_s / c["ramp_seconds"], 1.0),
            -np.clip(c["lateral_kp"] * (qpos[1] - self.origin_y)
                     + c["lateral_kv"] * self.velocity[1] + self.lateral_integral,
                     -c["lateral_limit_m_s"], c["lateral_limit_m_s"]),
        ])
        yaw_correction = np.clip(raw_yaw, -c["yaw_limit_rad"], c["yaw_limit_rad"])
        weight = heading_squash_weight(desired[0], self.squash_range)
        if weight:
            limit = c["yaw_limit_rad"]
            yaw_correction = (1 - weight) * yaw_correction + weight * limit * np.tanh(
                raw_yaw / limit
            )
        return command, float(yaw_correction)
