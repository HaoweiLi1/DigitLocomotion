"""Digit model, joint targets (rad, rad/s) and torque control (N m) in PyBullet."""

from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from .balance import anchor_pair, stance_ik

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("hip_roll", "hip_yaw", "hip_pitch", "knee", "toe_A", "toe_B")
]
HOME = np.array(
    [
        0.360407,
        0.01,
        0.02,
        0.03,
        0.001,
        0.001,
        -0.360407,
        -0.01,
        -0.02,
        -0.03,
        -0.001,
        -0.001,
    ]
)
TARGET = np.array(
    [0.360407, 0.1, 0.3, 0.1, 0.001, 0.001, -0.360407, -0.1, -0.3, -0.1, -0.001, -0.001]
)
# Absolute motor control range times gear ratio in model/xml/digit-v3.xml, rounded down.
MOTOR_LIMITS = np.array([113, 79, 216, 231, 41, 41] * 2)
SPRING_STIFFNESS = np.array([6000, 4375] * 2)  # Shin and heel, N m/rad
SPRING_DAMPING = 8.0  # N m s/rad
TOE_KP = 30.0
TOE_KD = 0.3


def pd_torque(
    q: np.ndarray, qd: np.ndarray, target: np.ndarray, target_v: np.ndarray, kp: float, kd: float
) -> np.ndarray:
    """Return clipped torques in N m with separate gains for the two toe motors on each leg."""
    position_gain = np.array(([kp] * 4 + [TOE_KP] * 2) * 2)
    velocity_gain = np.array(([kd] * 4 + [TOE_KD] * 2) * 2)
    torque = position_gain * (target - q) + velocity_gain * (target_v - qd)
    return np.clip(torque, -MOTOR_LIMITS, MOTOR_LIMITS)


class DigitSimulation:
    """One Digit model and its ground plane in the default PyBullet client."""

    def __init__(self, scenario: str, dt: float, gui: bool = False) -> None:
        """Load the scenario and close the heel and toe linkages on both legs."""
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        self.dt, self.scenario = dt, scenario
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.ground = p.loadURDF("plane.urdf")
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(dt)
        p.setPhysicsEngineParameter(
            numSolverIterations=100,
            deterministicOverlappingPairs=1,
            contactERP=0.2,
            contactBreakingThreshold=0.02,
        )
        self.fixed_base = scenario in ("viewer", "pd", "replay")
        self.model = ROOT / "model" / "urdf" / "digit-v3" / "digit-v3-armfixed.urdf"
        height = 1.5 if scenario in ("pd", "replay") else (1.35 if scenario == "drop" else 0.93399)
        self.robot = p.loadURDF(str(self.model), [0, 0, height], useFixedBase=self.fixed_base)
        self.joint_count = p.getNumJoints(self.robot)
        self.names = {p.getJointInfo(self.robot, i)[1].decode(): i for i in range(self.joint_count)}
        self.active = [self.names[name] for name in JOINTS]
        movable = [
            i for i in range(self.joint_count) if p.getJointInfo(self.robot, i)[2] != p.JOINT_FIXED
        ]
        p.setJointMotorControlArray(
            self.robot, movable, p.VELOCITY_CONTROL, forces=[0] * len(movable)
        )
        for i in range(self.joint_count):
            p.resetJointState(self.robot, i, 0)
            p.changeDynamics(self.robot, i, contactProcessingThreshold=0.005)
        # Compute all rod endpoints in the same unloaded pose.
        for side, sign in (("left", 1), ("right", -1)):
            p.resetJointState(self.robot, self.names[f"{side}_hip_roll"], sign * 0.360407)
        self.constraints = []
        for side, sign in (("left", -1), ("right", 1)):
            anchors = [
                ("heel_spring", "ach2", [0.113789, sign * 0.011056, 0]),
                ("toe_roll", "A2", [0.0179, sign * 0.009551, -0.054164]),
                ("toe_roll", "B2", [-0.0181, sign * 0.009551, -0.054164]),
            ]
            for start, end, point in anchors:
                parent = self.names[f"{side}_{start}"]
                child = self.names[f"{side}_{end}"]
                a, b = anchor_pair(self.robot, parent, child, point)
                cid = p.createConstraint(
                    self.robot, parent, self.robot, child, p.JOINT_POINT2POINT, [0, 0, 1], a, b
                )
                p.changeConstraint(cid, maxForce=5000)
                self.constraints.append(cid)

        self.balance = scenario in ("stand", "walk")
        self.springs = [
            self.names[f"{side}_{joint}"]
            for side in ("left", "right")
            for joint in ("shin", "heel_spring")
        ]
        self.feet = [self.names[f"{side}_toe_roll"] for side in ("left", "right")]
        if self.balance or scenario == "release":
            self.legs = [stance_ik(self, side) for side in ("left", "right")]
            position, orientation = p.getBasePositionAndOrientation(self.robot)
            p.resetBasePositionAndOrientation(
                self.robot, np.array(position) - [0, 0, 0.019], orientation
            )
        for foot in self.feet:
            p.changeDynamics(self.robot, foot, lateralFriction=1.0)
        p.changeDynamics(self.ground, -1, lateralFriction=1.0)
        # Presentation colors affect visual meshes only.
        for i in range(-1, self.joint_count):
            name = "torso" if i == -1 else p.getJointInfo(self.robot, i)[12].decode()
            color = [0.12, 0.18, 0.25, 1] if i == -1 else [0.65, 0.70, 0.74, 1]
            if any(part in name for part in ("hip_pitch", "knee", "toe_output", "arm")):
                color = [0.12, 0.57, 0.61, 1]
            p.changeVisualShape(self.robot, i, rgbaColor=color)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(2.8, 45, -14, [0, 0, 1])

    def reference(self, t: float, trajectory: str) -> tuple[np.ndarray, np.ndarray]:
        """Return joint positions and velocities at time t in seconds."""
        if trajectory == "constant":
            return TARGET.copy(), np.zeros(len(JOINTS))
        q, qd = HOME.copy(), np.zeros(len(JOINTS))
        w = 2 * np.pi * 0.35
        for offset, sign in ((0, 1), (6, -1)):
            q[offset + 2] = sign * (0.22 + 0.20 * np.sin(w * t))
            q[offset + 3] = sign * (0.18 + 0.16 * np.sin(w * t + 0.8))
            qd[offset + 2] = sign * 0.20 * w * np.cos(w * t)
            qd[offset + 3] = sign * 0.16 * w * np.cos(w * t + 0.8)
        return q, qd

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        """Read angles and angular velocities in JOINTS order."""
        states = p.getJointStates(self.robot, self.active)
        return np.array([s[0] for s in states]), np.array([s[1] for s in states])

    def step(self, command: np.ndarray) -> None:
        """Apply passive springs and one motor command (servo angles or direct torques)."""
        states = p.getJointStates(self.robot, self.springs)
        q, qd = np.array([s[:2] for s in states]).T
        p.setJointMotorControlArray(
            self.robot,
            self.springs,
            p.TORQUE_CONTROL,
            forces=-q * SPRING_STIFFNESS - qd * SPRING_DAMPING,
        )
        if self.balance:
            p.setJointMotorControlArray(
                self.robot,
                self.active,
                p.POSITION_CONTROL,
                targetPositions=command,
                positionGains=[0.08] * len(JOINTS),
                velocityGains=[1] * len(JOINTS),
                forces=MOTOR_LIMITS,
            )
        else:
            p.setJointMotorControlArray(
                self.robot, self.active, p.TORQUE_CONTROL, forces=command.tolist()
            )
        p.stepSimulation()

    def close(self) -> None:
        """Disconnect the simulation client."""
        p.disconnect(self.client)
