"""Proportional speed and PD heading corrections for straight walking."""

from src.control import Command, Correction, WalkingState


def controller(state: WalkingState, command: Command) -> Correction:
    """Return forward speed (m/s) and corrective hip yaw (rad)."""
    return Correction(
        forward=0.3 * (command.vx - state.vx),
        yaw=0.3 * (state.yaw - command.yaw) + 0.08 * state.yaw_rate,
    )
