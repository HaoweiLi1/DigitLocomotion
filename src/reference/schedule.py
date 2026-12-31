"""Speed-indexed gait parameters for one controller across its forward-command range."""

import numpy as np


GAIT_FIELDS = (
    "step_period_s", "com_height_m", "foot_clearance_m", "swing_toe_differential_rad",
    "support_knee_offset_rad", "landing_toe_offset_rad", "speed_feedforward_m_s",
)


class SpeedSchedule:
    """Interpolate gait parameters linearly between increasing forward-speed anchors.

    Every anchor gives the step period (s), COM height (m), swing clearance (m), swing toe
    motor differential (rad), the late-stance support-knee and incoming-toe offsets (rad) and
    the forward-command feedforward (m/s) that calibrates the planner to that gait.
    Controllers may require further fields, such as the Fourier planar reach (m), the
    swing hip-yaw weight, or the stance yaw-moment damping (Nm s/rad) and bound (Nm).
    Commands outside the anchored range are rejected.
    """

    def __init__(self, config: dict, extra_fields: tuple[str, ...] = ()):
        scalars = ("standing_start_limit_m_s", "settle_s", "acceleration_m_s2", "onset_phase")
        if (not isinstance(config, dict)
                or set(config) - {"height_transition_s", "lateral_recovery"}
                != {"version", "anchors", *scalars}
                or config["version"] != "speed-schedule-v1"):
            raise ValueError("Expected a complete speed-schedule-v1 configuration")
        self.height_transition_s = config.get("height_transition_s")
        if "height_transition_s" in config:
            duration = self.height_transition_s
            if ("step_reach_m" in extra_fields or type(duration) not in (int, float)
                    or not np.isfinite(duration) or duration <= 0):
                raise ValueError("Height transition requires an ALIP schedule and positive seconds")
        self.fields = GAIT_FIELDS + tuple(extra_fields)
        anchors = config["anchors"]
        if (not isinstance(anchors, list) or len(anchors) < 2
                or any(not isinstance(row, dict) or set(row) != {"speed_m_s", *self.fields}
                       for row in anchors)):
            raise ValueError(f"Each speed anchor requires speed_m_s and {list(self.fields)}")
        self.speeds = np.asarray([row["speed_m_s"] for row in anchors], dtype=float)
        self.values = {key: np.asarray([row[key] for row in anchors], dtype=float)
                       for key in self.fields}
        limits = np.asarray([config[key] for key in scalars], dtype=float)
        table = np.asarray(list(self.values.values()))
        if (not np.isfinite(limits).all() or not np.isfinite(table).all()
                or not np.isfinite(self.speeds).all() or self.speeds[0] <= 0
                or np.any(np.diff(self.speeds) <= 0)
                or np.any(self.values["step_period_s"] <= 0)
                or np.any(self.values["com_height_m"] <= 0)
                or np.any(self.values["foot_clearance_m"] < 0)
                or np.any(self.values.get("step_reach_m", np.ones(1)) <= 0.1)
                or np.any(abs(self.values.get("swing_yaw_scale", np.zeros(1)) - 0.5) > 0.5)
                or np.any(abs(self.values.get("yaw_action_scale", np.zeros(1)) - 0.5) > 0.5)
                or np.any(self.values.get("yaw_damping_nm_s_per_rad", np.zeros(1)) < 0)
                or np.any(self.values.get("stance_toe_damping_nm_s_per_rad", np.zeros(1)) < 0)
                or np.any(self.values.get("yaw_limit_nm", np.ones(1)) <= 0)):
            raise ValueError("Speed anchors require increasing speeds and physical gait values")
        if "min_step_width_m" in self.values:
            width = self.values["min_step_width_m"]
            recovery = config.get("lateral_recovery", {})
            if (np.any(width < .1) or np.any(width > self.values["step_reach_m"])
                    or np.any(width > min(.6, recovery.get("max_width_m", .6)))):
                raise ValueError("Minimum step width outside lateral or planar reach")
        for key in ("lift_arc_m", "landing_arc_m"):
            if key in self.values:
                arc = self.values[key]
                if np.any(arc < 0) or np.any(arc > self.values["step_reach_m"]):
                    raise ValueError("Outward swing arc outside planar reach")
        if "touchdown_extension_s" in self.values:
            extension = self.values["touchdown_extension_s"]
            if np.any(extension < 0) or np.any(extension > .2 * self.values["step_period_s"]):
                raise ValueError("Touchdown extension must fit within 20% of one step")
        if (not self.speeds[0] <= limits[0] <= self.speeds[-1] or limits[1] < 0
                or limits[2] <= 0 or not 0 < limits[3] < 1):
            raise ValueError("Invalid standing-start limit, settle time, slew rate or onset phase")
        self.config = config
        self.standing_start_limit, self.settle_s, self.acceleration, self.onset_phase = (
            float(value) for value in limits
        )

    def start_height(self, initial_m: float, target_m: float, time_s: float) -> float:
        """Blend measured support height into the gait with zero endpoint slopes."""
        u = min(1., time_s / self.height_transition_s)
        return target_m + (initial_m - target_m) * (1 - u)**2 * (1 + 2 * u)

    def checked(self, speed_m_s: float) -> float:
        """Return a finite command inside the anchored range, in m/s."""
        speed = float(speed_m_s)
        if not self.speeds[0] <= speed <= self.speeds[-1]:
            raise ValueError(
                f"Command must lie in [{self.speeds[0]}, {self.speeds[-1]}] m/s for this schedule"
            )
        return speed

    def at(self, speed_m_s: float) -> dict:
        """Return every scheduled gait value at one command inside the anchored range."""
        speed = self.checked(speed_m_s)
        return {key: float(np.interp(speed, self.speeds, column))
                for key, column in self.values.items()}
