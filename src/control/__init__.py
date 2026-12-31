"""Physical inputs and corrections for a user-supplied walking controller."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Command:
    """Requested world velocity in m/s and heading in radians."""

    vx: float
    vy: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Correction:
    """Forward command offset in m/s and corrective hip yaw in radians."""

    forward: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class WalkingState:
    """Measured motion in SI units. Motor arrays follow the twelve leg actuators."""

    time: float
    vx: float
    vy: float
    yaw: float
    yaw_rate: float
    stance: int
    phase: float
    position: np.ndarray
    velocity: np.ndarray
    physics: object

    @property
    def base_position(self) -> np.ndarray:
        """Pelvis position in world coordinates (m)."""
        return self.physics.d.qpos[:3].copy()

    @property
    def roll_pitch(self) -> tuple[float, float]:
        """Pelvis roll and pitch (rad)."""
        from src.robot import quaternion_to_euler

        return tuple(quaternion_to_euler(*self.physics.d.qpos[3:7])[:2])

    def foot_position(self, side: str) -> np.ndarray:
        """World position of the left or right sole (m)."""
        from src.simulation.mapping import digit_sole_pose

        return digit_sole_pose(self.physics.m, self.physics.d, side)[1]
