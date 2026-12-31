"""Adapt a Python gait planner to Digit's twelve leg targets and stance clock."""

from dataclasses import dataclass

import numpy as np

from src.control import Command, WalkingState


@dataclass(frozen=True)
class GaitTarget:
    """Leg angles (rad), rates (rad/s), support leg and step duration (s)."""

    position: np.ndarray
    velocity: np.ndarray
    stance: int
    step_period: float


class PythonGait:
    """Convert user targets to writable PD buffers without modifying planner state."""

    def __init__(self, planner):
        """Start without a period until the first target is available."""
        self.planner = planner
        self.duration = None

    def reset(self, state: WalkingState) -> None:
        """Initialize a new episode from the perturbed reset pose."""
        self.duration = None
        self.planner.reset(state)

    def targets(self, state: WalkingState, command: Command) -> tuple:
        """Validate one target and return measured and desired leg motion."""
        # A planner may edit its input arrays to construct a target.
        measured = state.position.copy(), state.velocity.copy()
        target = self.planner.update(state, command)
        if not isinstance(target, GaitTarget):
            raise TypeError("Gait.update must return a GaitTarget")
        if target.stance not in (-1, 0, 1):
            raise ValueError("Stance must be -1 (left), 0 (double) or 1 (right)")
        if not np.isfinite(target.step_period) or target.step_period <= 0:
            raise ValueError("Step period must be positive and finite")
        q = np.array(target.position, dtype=float, copy=True)
        dq = np.array(target.velocity, dtype=float, copy=True)
        if q.shape != (12,) or dq.shape != (12,) or not np.isfinite([q, dq]).all():
            raise ValueError("GaitTarget requires 12 finite positions and 12 finite velocities")
        self.duration = float(target.step_period)
        return (*measured, q, dq, int(target.stance))
