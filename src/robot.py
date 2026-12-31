"""Digit actuator order, limits and simulator observation conversions."""

import mujoco
import numpy as np
import math
from enum import Enum
from weakref import WeakKeyDictionary
from src.simulation.mapping import model_torque_limits as model_torque_limits, digit_id

# llapi constants
NUM_MOTORS = 20
NUM_JOINTS = 10

MOTOR_NAMES = [
    "left-hip-roll",
    "left-hip-yaw",
    "left-hip-pitch",
    "left-knee",
    "left-toe-A",
    "left-toe-B",
    "right-hip-roll",
    "right-hip-yaw",
    "right-hip-pitch",
    "right-knee",
    "right-toe-A",
    "right-toe-B",
    "left-shoulder-roll",
    "left-shoulder-pitch",
    "left-shoulder-yaw",
    "left-elbow",
    "right-shoulder-roll",
    "right-shoulder-pitch",
    "right-shoulder-yaw",
    "right-elbow",
]
JOINT_NAMES = [
    "left-shin",
    "left-tarsus",
    "left-toe-pitch",
    "left-toe-roll",
    "left-heel-spring",
    "right-shin",
    "right-tarsus",
    "right-toe-pitch",
    "right-toe-roll",
    "right-heel-spring",
]

TORQUE_LIMITS = [
    126.682458,
    79.176536,
    216.927898,
    231.316950,
    41.975942,
    41.975942,
    126.682458,
    79.176536,
    216.927898,
    231.316950,
    41.975942,
    41.975942,
    126.682458,
    126.682458,
    79.176536,
    126.682458,
    126.682458,
    126.682458,
    79.176536,
    126.682458,
]

DAMPING_LIMITS = [
    66.849046,
    26.112909,
    38.050020,
    38.050020,
    28.553161,
    28.553161,
    66.849046,
    26.112909,
    38.050020,
    38.050020,
    28.553161,
    28.553161,
    66.849046,
    66.849046,
    26.112909,
    66.849046,
    66.849046,
    66.849046,
    26.112909,
    66.849046,
]

VELOCITY_LIMITS = [
    4.581489,
    7.330383,
    8.508480,
    8.508480,
    11.519173,
    11.519173,
    4.581489,
    7.330383,
    8.508480,
    8.508480,
    11.519173,
    11.519173,
    4.581489,
    4.581489,
    7.330383,
    4.581489,
    4.581489,
    4.581489,
    7.330383,
    4.581489,
]


# Joint-output speed limits for torque-driven walking, rad/s, from the <limit velocity>
# entries of models/digit/digit-v3-armfixed-springfixed.urdf. Keep the saved actor input
# scales above.
WALKING_SPEED_LIMITS = np.array(
    [12.15, 12.15, 8.5, 8.5085, 11.5, 11.5] * 2 + [12.5, 12.5, 10.0, 12.5] * 2
)


def quaternion_to_euler(qw, qx, qy, qz):
    """Convert a scalar-first quaternion to roll, pitch and yaw in radians."""
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx**2 + qy**2)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (qw * qy - qz * qx)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)  # Use 90 degrees if out of range
    else:
        pitch = math.asin(sinp)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy**2 + qz**2)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class _MujocoIndices:
    """Structural IDs only; no model references or mutable model parameters are retained."""

    def __init__(self, model):
        self.motor_joints = np.array(
            [digit_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in MOTOR_NAMES]
        )
        self.passive_joints = np.array(
            [digit_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
        )
        for ids, names, kind in (
            (self.motor_joints, MOTOR_NAMES, "motor"),
            (self.passive_joints, JOINT_NAMES, "joint"),
        ):
            missing = np.flatnonzero(ids < 0)
            if missing.size:
                raise KeyError(f"Couldn't find {kind}", names[missing[0]])
        actuators = np.array(
            [digit_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in MOTOR_NAMES]
        )
        self.fixed_motors = np.flatnonzero(actuators < 0)
        if self.fixed_motors.size and self.fixed_motors[0] < 12:
            raise KeyError(
                "Missing actuator for a non-fixed motor", MOTOR_NAMES[self.fixed_motors[0]]
            )
        self.fixed_joints = self.motor_joints[self.fixed_motors]
        self.active_motors = np.flatnonzero(actuators >= 0)
        self.actuators = actuators[self.active_motors]


_MUJOCO_INDICES = WeakKeyDictionary()


def read_mujoco(m: mujoco.MjModel, d: mujoco.MjData, observation):
    """Update and return the native 20-motor/10-passive observation in place, using float64.

    Translation is world-frame metres; orientation is wxyz. Linear/angular velocity are in the
    base frame (m/s, rad/s); joints use rad, rad/s and N m. Preserve MuJoCo's rotation arithmetic.
    Model names/topology are fixed after loading; live state, gear and fixed-arm limits are read
    on every call. The cache expires with the model and never retains an observation's buffers.
    """
    indices = _MUJOCO_INDICES.get(m)
    if indices is None:
        indices = _MujocoIndices(m)
        _MUJOCO_INDICES[m] = indices
    if indices.fixed_joints.size:
        invalid = np.logical_not(m.jnt_limited[indices.fixed_joints]) | (
            np.ptp(m.jnt_range[indices.fixed_joints], axis=1) > 1e-4
        )
        if invalid.any():
            motor = indices.fixed_motors[np.flatnonzero(invalid)[0]]
            raise KeyError("Missing actuator for a non-fixed motor", MOTOR_NAMES[motor])

    observation.time = d.time
    observation.error = 0
    base, imu = observation.base, observation.imu
    motor, joint = observation.motor, observation.joint
    base.translation = d.qpos[:3]
    orientation = base.orientation
    orientation.w, orientation.x, orientation.y, orientation.z = d.qpos[3:7]
    rotation, velocity = np.empty(9, dtype=np.float64), np.empty(3, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, d.qpos[3:7])
    mujoco.mju_mulMatTVec(velocity, rotation.reshape(3, 3), d.qvel[:3])
    base.linear_velocity = velocity
    base.angular_velocity = d.qvel[3:6]
    orientation = imu.orientation
    orientation.w = orientation.x = orientation.y = orientation.z = 0
    imu.angular_velocity.fill(0)
    imu.linear_acceleration.fill(0)
    imu.magnetic_field.fill(0)
    motor.position = d.qpos[m.jnt_qposadr[indices.motor_joints]]
    motor.velocity = d.qvel[m.jnt_dofadr[indices.motor_joints]]
    torque = motor.torque
    torque.fill(0)
    torque[indices.active_motors] = (
        d.actuator_force[indices.actuators] * m.actuator_gear[indices.actuators, 0]
    )
    joint.position = d.qpos[m.jnt_qposadr[indices.passive_joints]]
    joint.velocity = d.qvel[m.jnt_dofadr[indices.passive_joints]]
    return observation


def read_bullet(p, observation):
    """Read a PyBullet state into the shared observation."""
    import pybullet as pb

    observation.time = p.simulation_time
    observation.error = 0

    base_position, base_orientation = pb.getBasePositionAndOrientation(p.robot_id, p.server_id)

    observation.base.translation = base_position
    observation.base.orientation.x = base_orientation[0]
    observation.base.orientation.y = base_orientation[1]
    observation.base.orientation.z = base_orientation[2]
    observation.base.orientation.w = base_orientation[3]

    base_lin_vel, base_ang_vel = pb.getBaseVelocity(p.robot_id, p.server_id)

    rotation = np.asarray(pb.getMatrixFromQuaternion(base_orientation)).reshape(3, 3)
    observation.base.linear_velocity = rotation.T @ np.asarray(base_lin_vel)
    observation.base.angular_velocity = rotation.T @ np.asarray(base_ang_vel)

    observation.imu.orientation.w = 0
    observation.imu.orientation.x = 0
    observation.imu.orientation.y = 0
    observation.imu.orientation.z = 0

    for j in range(3):
        observation.imu.angular_velocity[j] = 0

    for j in range(3):
        observation.imu.linear_acceleration[j] = 0

    for j in range(3):
        observation.imu.magnetic_field[j] = 0

    for j in range(NUM_MOTORS):
        joint_id = p.jointNameToId[MOTOR_NAMES[j]]
        joint_info = pb.getJointState(p.robot_id, joint_id, p.server_id)

        observation.motor.position[j] = joint_info[0]
        observation.motor.velocity[j] = joint_info[1]
        observation.motor.torque[j] = joint_info[3]

    for j in range(NUM_JOINTS):
        joint_id = p.jointNameToId[JOINT_NAMES[j]]
        joint_info = pb.getJointState(p.robot_id, joint_id, p.server_id)

        observation.joint.position[j] = joint_info[0]
        observation.joint.velocity[j] = joint_info[1]

    return observation


class Motor(Enum):
    LEFT_HIP_ROLL = 0
    LEFT_HIP_YAW = 1
    LEFT_HIP_PITCH = 2
    LEFT_KNEE = 3
    LEFT_TOE_A = 4
    LEFT_TOE_B = 5
    RIGHT_HIP_ROLL = 6
    RIGHT_HIP_YAW = 7
    RIGHT_HIP_PITCH = 8
    RIGHT_KNEE = 9
    RIGHT_TOE_A = 10
    RIGHT_TOE_B = 11
    LEFT_SHOULDER_ROLL = 12
    LEFT_SHOULDER_PITCH = 13
    LEFT_SHOULDER_YAW = 14
    LEFT_ELBOW = 15
    RIGHT_SHOULDER_ROLL = 16
    RIGHT_SHOULDER_PITCH = 17
    RIGHT_SHOULDER_YAW = 18
    RIGHT_ELBOW = 19


class Stance(Enum):
    LEFT = 0
    RIGHT = 1
    DOUBLE = 2
