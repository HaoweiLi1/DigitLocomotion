"""Damp measured foot slip through the proximal leg joints under solved support load.

Inputs are the solved contacts of an accepted physics tick and the generalized velocity from
the start of that tick. The output is a joint-torque change (Nm) for the next command. Contact
points, velocities (m/s) and requested foot forces (N) use the world frame.
"""

import mujoco
import numpy as np

from src import robot
from src.simulation.contacts import FootContactLoads


FORCE_PER_LOAD = 0.10  # Largest requested foot force per unit normal load, dimensionless.
SLIP_DEADBAND_M_S = 0.05
SLIP_RAMP_M_S = 0.30  # Speed span above the deadband that reaches the full request.
LOAD_CAP_N = 470.0  # Total normal load above which the summed request stops growing.
PROXIMAL_NAMES = tuple(name for name in robot.MOTOR_NAMES[:12] if "toe" not in name)


class SupportDamping:
    """Oppose world-axis contact-point velocity with one pending proximal torque change.

    `last_peak_nm` is the largest applied change after clipping and `last_clips` the number of
    proximal commands beyond their caps, both from the latest `apply`.
    """

    def __init__(self, model: mujoco.MjModel, axes: str) -> None:
        """Bind the foot bodies and eight proximal drives for world axes "x", "y" or "xy"."""
        if not isinstance(axes, str) or axes not in ("x", "y", "xy"):
            raise ValueError('support_damping must be "x", "y" or "xy"')
        self.model = model
        self.axis_mask = np.array([axis in axes for axis in "xy"], dtype=float)
        self.loads = FootContactLoads(model)
        aids = [robot.digit_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in PROXIMAL_NAMES]
        if min(aids) < 0:
            raise ValueError("Support damping requires the eight direct proximal leg hinges")
        self.dofs = model.jnt_dofadr[model.actuator_trnid[aids, 0]]
        self.jacobian = np.zeros((3, model.nv))
        self.motor_names = None
        self.reset()

    def reset(self) -> None:
        """Clear the pending change and the counters of the latest command."""
        self.pending = None
        self.last_peak_nm = 0.0
        self.last_clips = 0

    def observe(
        self, data: mujoco.MjData, qvel_before: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Store one change and return load (N), X and Y slip sums (N m/s) and peak (Nm)."""
        self.pending = None
        model = self.model
        total = 0.0
        weighted_speed = np.zeros(2)
        change = np.zeros(len(self.dofs))
        for index, contact in enumerate(data.contact):
            first, second = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
            if first != 0 and second != 0:
                continue
            body = second if first == 0 else first
            if self.loads.side_by_body[body] < 0:
                continue
            normal = self.loads.normal_load_n(model, data, index)
            if normal <= 0:
                continue
            # Euler mj_step leaves contacts and Jacobian inputs at the start-of-tick pose.
            mujoco.mj_jac(model, data, self.jacobian, None, contact.pos, body)
            planar = self.jacobian[:2]
            velocity = planar @ qvel_before
            speed = abs(velocity)
            total += normal
            weighted_speed += normal * speed
            ramp = np.clip((speed - SLIP_DEADBAND_M_S) / SLIP_RAMP_M_S, 0, 1)
            foot_force = -FORCE_PER_LOAD * normal * np.sign(velocity) * ramp * self.axis_mask
            # The force acts on the foot, so its generalized effort is +J.T @ F.
            change += planar[:, self.dofs].T @ foot_force
        if total == 0:
            return 0.0, 0.0, 0.0, 0.0
        change *= min(1.0, LOAD_CAP_N / total)
        if change.any():
            self.pending = change
        return (total, float(weighted_speed[0]), float(weighted_speed[1]),
                float(abs(change).max()))

    def apply(
        self, torque: np.ndarray, names: list[str] | tuple[str, ...], caps: np.ndarray,
    ) -> np.ndarray:
        """Consume the pending change once and bound the proximal torques by `caps`, in Nm."""
        change, self.pending = self.pending, None
        self.last_peak_nm = 0.0
        self.last_clips = 0
        if change is None:
            return torque
        key = tuple(names)
        if key != self.motor_names:
            self.columns = np.array([key.index(name) for name in PROXIMAL_NAMES])
            self.motor_names = key
        incoming = torque[self.columns]
        limits = caps[self.columns]
        raw = incoming + change
        bounded = np.clip(raw, -limits, limits)
        applied = torque.copy()
        applied[self.columns] = bounded
        self.last_peak_nm = float(abs(bounded - incoming).max())
        self.last_clips = int(np.count_nonzero(abs(raw) > limits))
        return applied
