"""Contact-aware yaw allocation and bounded heading/rate feedback for speed policies."""

import numpy as np


class HeadingYawControl:
    """Allocate a stance-independent steering angle to two hip-yaw residuals.

    Heading/rate inputs are wrapped world yaw radians and Euler yaw rate rad/s. Loads are
    [left, right] ground normal forces in N. All outputs stay within the original 0.04 rad
    per-hip envelope. Lower-speed episodes bypass this controller exactly.
    """

    def __init__(self, config: dict, speed_m_s: float) -> None:
        required = {"version", "speed_range_m_s", "allocation", "policy_weight",
                    "heading_gain_per_s", "rate_gain_s", "rate_limit_rad_s",
                    "rate_filter_s", "contact_filter_s", "contact_threshold_n",
                    "swing_scale", "flight_scale"}
        if set(config) != required or config["version"] not in ("contact-yaw-v1", "contact-yaw-v2"):
            raise ValueError("Expected a complete versioned contact-yaw configuration")
        if config["allocation"] not in ("scheduled", "contact"):
            raise ValueError("Yaw allocation must be scheduled or contact")
        numeric = [v for k, v in config.items() if k not in
                   ("version", "allocation", "speed_range_m_s", "swing_scale")]
        swing_min = -1.0 if config["version"] == "contact-yaw-v2" else 0.0
        speeds = np.asarray(config["speed_range_m_s"], dtype=float)
        if (speeds.shape != (2,) or not np.isfinite(speeds).all() or not speeds[0] < speeds[1]
                or not np.isfinite(numeric).all() or min(numeric) < 0
                or any(config[k] > 1 for k in ("policy_weight", "flight_scale"))
                or not swing_min <= config["swing_scale"] <= 1.0
                or config["rate_limit_rad_s"] <= 0 or config["contact_threshold_n"] <= 0):
            raise ValueError("Invalid yaw gains, speed range, weights or contact threshold")
        self.config = dict(config)
        self.set_speed(speed_m_s)
        self.reset()

    def set_speed(self, speed_m_s: float) -> None:
        """Blend in the controller across the configured forward-command range, in m/s."""
        low, high = self.config["speed_range_m_s"]
        self.activation = float(np.clip((speed_m_s - low) / (high - low), 0, 1))

    def reset(self) -> None:
        self.rate = None
        self.loads = None
        self.last = {}

    def update(
        self, heading_rad: float, yaw_rate_rad_s: float, loads_n: np.ndarray, stance: int,
        policy_intent_rad: float, dt_s: float,
    ) -> np.ndarray:
        """Return left/right hip offsets (rad); update filters once per physics step."""
        c = self.config
        if self.rate is None:
            self.rate = float(yaw_rate_rad_s)
            self.loads = np.asarray(loads_n, dtype=float).copy()
        rate_alpha = -np.expm1(-dt_s / c["rate_filter_s"]) if c["rate_filter_s"] else 1.0
        load_alpha = -np.expm1(-dt_s / c["contact_filter_s"]) if c["contact_filter_s"] else 1.0
        self.rate += rate_alpha * (yaw_rate_rad_s - self.rate)
        self.loads += load_alpha * (loads_n - self.loads)
        target_rate = float(np.clip(-c["heading_gain_per_s"] * heading_rad,
                                    -c["rate_limit_rad_s"], c["rate_limit_rad_s"]))
        feedback = c["rate_gain_s"] * (self.rate - target_rate)
        raw = c["policy_weight"] * policy_intent_rad + (1 - c["policy_weight"]) * feedback
        steering = float(np.clip(raw, -0.04, 0.04))
        planned = np.array([1., 0.]) if stance == -1 else np.array([0., 1.])
        support = planned
        strength = 1.0
        if c["allocation"] == "contact":
            total = float(self.loads.sum())
            if total >= c["contact_threshold_n"]:
                support = self.loads / total
            else:
                strength = c["flight_scale"]
        # V2 can align swing and support offsets; V1 retains opposing swing steering.
        residual = strength * steering * (c["swing_scale"] * (1 - support) - support)
        self.last = dict(target_yaw_rate_rad_s=target_rate, filtered_yaw_rate_rad_s=self.rate,
                         raw_steering_rad=float(raw), applied_steering_rad=steering,
                         contact_loads_n=self.loads.tolist(), support_weights=support.tolist(),
                         flight_scale=strength, hip_residual_rad=residual.tolist())
        return residual
