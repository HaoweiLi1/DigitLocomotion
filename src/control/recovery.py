"""Estimate lateral disturbances from world Y momentum and ground force in SI units."""

import math

import mujoco
import numpy as np

from src.simulation.mapping import body_id


class LateralRecovery:
    """Track unexpected lateral acceleration and hold capture placement across steps."""

    def __init__(self, model: mujoco.MjModel, reference: str, config: dict) -> None:
        """Use the model's total mass and physics clock for the momentum balance."""
        width = "max_width_m" if reference == "fourier-straight" else "min_width_m"
        required = {"trigger_m_s2", "steps"}
        if reference != "mpc":
            required.update((width, "toe_gain_nm_s_per_m", "toe_lever_m"))
        if reference == "alip":
            required.add("first_max_width_m")
            if isinstance(config, dict) and "stance_toe_gain_nm_s_per_m" in config:
                required.add("stance_toe_gain_nm_s_per_m")
        if reference in ("alip", "pdpi"):
            required.update(("yaw_damping_nm_s_per_rad", "yaw_limit_nm"))
        brake = {"yaw_preview_s", "brake_start_rad", "brake_full_rad",
                 "brake_damping_nm_s_per_rad", "brake_limit_nm"}
        self.brake = reference == "mpc" or (
            reference in ("alip", "pdpi") and isinstance(config, dict) and "yaw_preview_s" in config
        )
        if self.brake:
            required.update(brake)
        if (reference not in ("alip", "pdpi", "mpc", "fourier-straight")
                or not isinstance(config, dict) or set(config) != required
                or type(config["steps"]) is not int
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                       for v in config.values())
                or self.brake and config["brake_start_rad"] >= config["brake_full_rad"]
                or reference != "mpc" and not 0.1 <= config[width] <= 0.6
                or reference == "alip" and not config[width] <= config["first_max_width_m"] <= .6):
            raise ValueError("Invalid lateral recovery settings for this schedule")
        self.model = model
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Discard the previous episode's velocity, ground reaction and recovery window."""
        self.assist_roll = False
        self.stance_roll = False
        self.limit_swing = False
        self.delta_v_m_s = 0.
        self.previous_velocity = None
        self.last_trigger_s = -math.inf
        self.repeated = False
        self.until_s = 0.
        self.active = False

    def update(self, data: mujoco.MjData, period_s: float, stance: int) -> bool:
        """Consume one completed physics tick and return whether placement should change."""
        # mj_step retains pre-integration body velocities and the corresponding reactions.
        # Internal constraints cancel in the free base's world Y translation.
        mujoco.mj_subtreeVel(self.model, data)
        velocity = data.subtree_linvel[0, 1]
        dt = self.model.opt.timestep
        if self.previous_velocity is not None:
            acceleration = (velocity - self.previous_velocity) / dt
            disturbance = acceleration - self.ground_acceleration
            self.delta_v_m_s *= 1 - dt / period_s
            if abs(disturbance) > self.config["trigger_m_s2"]:
                # One quiet policy interval separates a fresh impact from a pulse
                # straddling support transfer. Preserve the accumulated momentum.
                repeated = (self.active and disturbance * self.delta_v_m_s > 0
                            and data.time - self.last_trigger_s >= .020 + dt / 2)
                self.last_trigger_s = data.time
                if repeated:
                    self.repeated = True
                if not self.active and "toe_lever_m" in self.config:
                    # At onset choose the available lever from actual world foot geometry.
                    # A trailing swing foot still has room to replan before landing.
                    left = data.body(body_id(self.model, "left-foot")).xpos
                    right = data.body(body_id(self.model, "right-foot")).xpos
                    swing_x, swing_y = stance * (left[:2] - right[:2])
                    toward_swing = swing_y * disturbance > 0
                    self.stance_roll = (
                        not toward_swing and "stance_toe_gain_nm_s_per_m" in self.config
                    )
                    self.assist_roll = self.stance_roll or (toward_swing and swing_x >= 0)
                    self.limit_swing = toward_swing and swing_x < 0
                    self.delta_v_m_s = 0.
                self.delta_v_m_s += disturbance * dt
                self.until_s = data.time + self.config["steps"] * period_s
        self.previous_velocity = velocity
        self.ground_acceleration = data.qfrc_constraint[1] / self.model.body_subtreemass[0]
        self.active = data.time < self.until_s
        if not self.active:
            self.repeated = False
        return self.active

    def apply_roll(self, torque: np.ndarray, names: list[str], caps: np.ndarray,
                   contact: dict) -> None:
        """Add paired toe effort in Nm to shift pressure toward the measured disturbance."""
        # The two toe drives have the same roll sign and opposite pitch signs on each leg.
        gain = "stance_toe_gain_nm_s_per_m" if self.stance_roll else "toe_gain_nm_s_per_m"
        request = -self.config[gain] * self.delta_v_m_s
        for side in ("left", "right"):
            bound = self.config["toe_lever_m"] * contact[side + "_load_n"]
            if bound > 0:
                effort = max(-bound, min(bound, request))
                for suffix in ("-toe-A", "-toe-B"):
                    i = names.index(side + suffix)
                    torque[i] = max(-caps[i], min(caps[i], torque[i] + effort))
