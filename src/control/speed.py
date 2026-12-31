"""Hand-designed heading PD and forward-speed PI for the documented speed-v1 action space."""

import numpy as np


def heading_squash_range(value):
    """Validate an optional increasing forward-command interval, in m/s."""
    if value is None:
        return None
    interval = np.asarray(value, dtype=float)
    if (interval.shape != (2,) or not np.isfinite(interval).all()
            or interval[0] < 0 or interval[0] >= interval[1]):
        raise ValueError("Heading squash requires two finite increasing speeds")
    return interval.copy()


def heading_squash_weight(speed_m_s: float, interval) -> float:
    """Return a dimensionless blend from legacy clipping to a bounded tanh heading PD."""
    if interval is None:
        return 0.0
    return float(np.clip((speed_m_s - interval[0]) / (interval[1] - interval[0]), 0, 1))


class HeadingSpeedFeedback:
    """Return bounded normalized yaw/forward actions; construct once per episode.

    Heading inputs are stance-conditioned radians and rad/s (speed-v1 indices 61/62).
    Equal and opposite hip corrections use explicit hand gains, with no learned coefficients.
    The PI integral starts after the two-second command ramp and stops winding into saturation.
    """

    def __init__(self, config: dict, control_dt: float):
        required = {"heading_kp", "heading_kd_s", "speed_feedforward_m_s", "speed_kp",
                    "speed_ki_per_s"}
        optional = "heading_squash_speed_range_m_s"
        if (set(config) - {optional} != required
                or not np.isfinite([config[key] for key in required]).all()):
            raise ValueError("Expected finite hand-feedback gains with the documented fields")
        if any(config[key] < 0 for key in required) or control_dt <= 0:
            raise ValueError("Feedback gains must be nonnegative and control_dt positive")
        self.squash_range = heading_squash_range(config.get(optional))
        self.config = dict(config)
        self.dt = control_dt
        self.integral = 0.0

    def __call__(self, state: np.ndarray, *, scheduled_offset=0.0) -> np.ndarray:
        """Account for the current gait feedforward when testing the combined PI limit."""
        c = self.config
        yaw = c["heading_kp"] * state[61] * .1 + c["heading_kd_s"] * state[62] * .5
        error = -state[47] * .5
        base = c["speed_feedforward_m_s"] + c["speed_kp"] * error
        increment = c["speed_ki_per_s"] * self.dt * error if state[63] >= 1 else 0.
        candidate = base + self.integral + increment
        # The raw action and the sum with gait feedforward are both clipped.
        if all(abs(value) <= .8 or value * increment < 0
               for value in (candidate, candidate + scheduled_offset)):
            self.integral += increment
        forward = np.clip(base + self.integral, -.8, .8)
        action = np.clip([yaw / .04, -yaw / .04, forward / .8], -1, 1)
        weight = heading_squash_weight(state[54], self.squash_range)
        if weight:
            value = (1 - weight) * action[0] + weight * np.tanh(yaw / .04)
            action[:2] = [value, -value]
        return action
