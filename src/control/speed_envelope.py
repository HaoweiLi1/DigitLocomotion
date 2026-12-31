"""Bounded braking that keeps commanded drives inside their joint-speed limits."""

import numpy as np

from src import robot


class SpeedEnvelope:
    """Blend commanded joint torque toward full opposing torque near each speed limit.

    Commands pass unchanged below `start_fraction` of a drive's speed limit. Above it the
    applied torque moves linearly toward the opposing torque limit, which it reaches at the
    speed limit. Speeds are the measured joint-output rates of `physics.motor_names` in
    rad/s; torques are joint torques in Nm. `braking_steps` counts calls that changed a
    command. The simulator rejects a tick that still leaves a drive above its limit.
    """

    def __init__(self, physics, start_fraction: float = 0.90):
        if not 0 < start_fraction < 1:
            raise ValueError("Braking must start inside the speed limit")
        self.start_fraction = start_fraction
        self.names = list(physics.motor_names)
        self.speed_limits = np.asarray(physics.motor_speed_limits, dtype=float)
        declared = [robot.TORQUE_LIMITS[robot.MOTOR_NAMES.index(name)] for name in self.names]
        self.torque_limits = robot.model_torque_limits(physics.m, self.names, declared)
        self.indices = {}
        self.braking_steps = 0

    def reset(self):
        self.braking_steps = 0

    def apply(self, torque, names, speed):
        """Return the torques to apply for the named drives at the measured speeds."""
        key = tuple(names)
        index = self.indices.get(key)
        if index is None:
            index = self.indices[key] = np.array([self.names.index(name) for name in key])
        torque = np.asarray(torque, dtype=float)
        speed = np.asarray(speed, dtype=float)[index]
        ratio = abs(speed) / self.speed_limits[index]
        near = ratio > self.start_fraction
        if not near.any():
            return torque
        weight = np.clip((ratio[near] - self.start_fraction) / (1 - self.start_fraction), 0, 1)
        brake = -np.sign(speed[near]) * self.torque_limits[index][near]
        applied = torque.copy()
        applied[near] += weight * (brake - torque[near])
        self.braking_steps += bool(np.any(applied != torque))
        return applied
