"""Free-base stance and slow walking on level ground. All distances are in metres."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pybullet as p

if TYPE_CHECKING:
    from .simulation import DigitSimulation

SETTLE_TIME = 1.0


def rotation(quaternion) -> np.ndarray:
    """Convert a PyBullet quaternion to a local-to-world rotation."""
    return np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)


def anchor_pair(robot: int, parent: int, child: int, point) -> tuple[np.ndarray, np.ndarray]:
    """Express a link-frame connection point in both PyBullet inertial frames at rest."""
    a, b = p.getLinkStates(robot, [parent, child], computeForwardKinematics=True)
    world = np.array(a[4]) + rotation(a[5]) @ point
    return rotation(a[1]).T @ (world - a[0]), rotation(b[1]).T @ (world - b[0])


def stance_ik(sim: DigitSimulation, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Solve one standing leg and linearize its six motor targets for small foot motions."""
    robot = sim.robot
    foot = sim.names[f"{side}_toe_roll"]
    motors = [i for i in sim.active if p.getJointInfo(robot, i)[1].decode().startswith(side)]
    links = []
    for cid in sim.constraints:
        _, parent, _, child, _, _, a, b = p.getConstraintInfo(cid)[:8]
        if parent in (foot, sim.names[f"{side}_heel_spring"]):
            links.append((parent, child, a, b))

    # Six foot coordinates and three 3D closures. Springs start unloaded.
    joints = sorted(
        motors
        + [
            sim.names[f"{side}_{name}"]
            for name in (
                "achilles_rod",
                "ach2",
                "tarsus",
                "toe_A_rod",
                "A2",
                "toe_B_rod",
                "B2",
                "toe_pitch",
                "toe_roll",
            )
        ]
    )
    q = np.array([s[0] for s in p.getJointStates(robot, joints)])
    origin, orientation = p.getLinkState(robot, foot, computeForwardKinematics=True)[:2]

    def residual() -> np.ndarray:
        """Centre the sole under the hip, level it and close all three rods."""
        position, quat = p.getLinkState(robot, foot, computeForwardKinematics=True)[:2]
        matrix = rotation(quat) @ rotation(orientation).T
        skew = (matrix - matrix.T) / 2
        pose = np.r_[np.array(position) - origin, skew[2, 1], skew[0, 2], skew[1, 0]]
        errors = [pose - [-0.082, 0, 0, 0, 0.16, 0]]
        for parent, child, a, b in links:
            u, v = p.getLinkStates(robot, [parent, child], computeForwardKinematics=True)
            errors.append(
                (np.array(u[0]) + rotation(u[1]) @ a) - (np.array(v[0]) + rotation(v[1]) @ b)
            )
        return np.concatenate(errors)

    epsilon = 1e-5
    for _ in range(6):
        error = residual()
        columns = []
        for joint, angle in zip(joints, q):
            p.resetJointState(robot, joint, angle + epsilon)
            columns.append((residual() - error) / epsilon)
            p.resetJointState(robot, joint, angle)
        inverse = np.linalg.inv(np.array(columns).T)
        q -= inverse @ error
        for joint, angle in zip(joints, q):
            p.resetJointState(robot, joint, angle)
    indices = [joints.index(j) for j in motors]
    return q[indices], inverse[indices, :6]


@dataclass(frozen=True)
class Gait:
    """Nominal step length and foot lift in metres, and time per step in seconds."""

    step_length: float = 0.12
    step_time: float = 1.25
    step_height: float = 0.060

    def foot_motion(self, phase: float, leg: int) -> tuple[float, float, float]:
        """Lift the swing foot before advancing it and lower it before changing support."""
        cycle = (phase + leg) % 2
        lift = min(1.0, max(0.0, (cycle - 0.14) / 0.72))
        swing = min(1.0, max(0.0, (cycle - 0.24) / 0.52))
        advance = 1 - np.cos(np.pi * swing)
        if phase < 1:
            # Start with both feet aligned and take a half swing on the left.
            forward = -0.5 * phase + (0.5 * advance if leg == 0 else 0)
        else:
            forward = -0.5 - cycle + advance
        return (
            self.step_length * forward,
            0.070 * np.sin(np.pi * phase),
            self.step_height * np.sin(np.pi * lift) ** 2,
        )

    def target(self, sim: DigitSimulation, time_s: float) -> np.ndarray:
        """Adjust foot orientation from torso tilt and angular velocity at 1 kHz."""
        roll, pitch, _ = p.getEulerFromQuaternion(p.getBasePositionAndOrientation(sim.robot)[1])
        wx, wy, _ = p.getBaseVelocity(sim.robot)[1]
        phase = max(0.0, (time_s - SETTLE_TIME) / self.step_time) if sim.scenario == "walk" else 0.0
        targets = []
        for leg, (stance, inverse) in enumerate(sim.legs):
            xyz = self.foot_motion(phase, leg)
            delta = np.array([*xyz, 0.50 * roll + 0.03 * wx, 0.45 * pitch + 0.045 * wy, 0])
            targets.append(stance + inverse @ delta)
        return np.concatenate(targets)
