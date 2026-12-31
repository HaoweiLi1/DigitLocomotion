"""Leg PD with stance-specific gains and the measured motor torque limits."""

from pathlib import Path
from copy import deepcopy
import json
import numpy as np
from src import robot
from src.paths import CONFIGS


class FeedforwardPD:
    def __init__(self, config_file=None, limit_torque=False, config=None):
        path = Path(config_file) if config_file is not None else CONFIGS / "walking_pd.json"
        config = deepcopy(config) if config is not None else json.loads(path.read_text())
        self.config = config
        self.kp = config["kp"]
        self.kd = config["kd_ratio"] * np.asarray(robot.DAMPING_LIMITS)
        self.feed_forward_torque = config["feed_forward_torque"]
        self.limit_torque = limit_torque
        self.torque_limit_events = 0
        self.torque_limits = np.asarray(robot.TORQUE_LIMITS[:12], dtype=float)
        self.stance_leg = robot.Stance.LEFT
        self.stance_toe_damping_nm_s_per_rad = 0.

    def update(self, position, velocity, target_position, target_velocity, stance=0):
        stance = -1 if stance == -1 else 1 if stance == 1 else 0
        error = target_position - position
        bounded_rate = np.clip(target_velocity[:12], -robot.WALKING_SPEED_LIMITS[:12],
                               robot.WALKING_SPEED_LIMITS[:12])
        rate_error = bounded_rate - velocity[:12]
        torque = np.zeros(12)
        self.stance_leg = {-1: robot.Stance.LEFT, 1: robot.Stance.RIGHT}.get(
            stance, robot.Stance.DOUBLE
        )
        for offset, side in ((0, -1), (6, 1)):
            role = "st" if stance in (0, side) else "sw"
            for joint, name in enumerate(("hiproll", "hipyaw", "hippitch", "knee")):
                index = offset + joint
                torque[index] = (
                    self.kp[f"kp_{name}_{role}"] * error[index] + self.kd[index] * rate_error[index]
                )
            # Double support controls both feet. Single support can dissipate toe motion.
            if stance != side:
                for index in (offset + 4, offset + 5):
                    torque[index] = (
                        self.kp["kp_toe_sw"] * error[index] + self.kd[index] * rate_error[index]
                    )
            elif self.stance_toe_damping_nm_s_per_rad:
                toes = slice(offset + 4, offset + 6)
                torque[toes] = -self.stance_toe_damping_nm_s_per_rad * velocity[toes]
        if stance in (-1, 1):
            offset = 0 if stance == -1 else 6
            # The left/right joint axes have opposite signs.
            torque[offset + 3] -= stance * self.feed_forward_torque["u_knee_comp_"]
            torque[offset] += stance * self.feed_forward_torque["u_hiproll_comp_"]
        if not np.isfinite(torque).all():
            raise ValueError("Non-finite PD torque")
        if self.limit_torque:
            bounded = np.clip(torque, -self.torque_limits, self.torque_limits)
            self.torque_limit_events += int(np.count_nonzero(bounded != torque))
            torque = bounded
        return torque, robot.MOTOR_NAMES[:12]
