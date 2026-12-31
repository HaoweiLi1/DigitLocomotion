from src.paths import ROOT
import pybullet as pb
import pybullet_data
import numpy as np


class BulletSimulation:
    def __init__(
        self, time_step=5e-4, qpos_initial_filename="", qvel_initial_filename="", gui=True
    ) -> None:
        self.backend = "pybullet"

        # initialize pybullet
        self.server_id = pb.connect(pb.GUI if gui else pb.DIRECT)
        self.step_id = 0
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.server_id)
        self.simulation_time = 0

        pb.loadURDF("plane.urdf", [0, 0, 0], physicsClientId=self.server_id)
        pb.setGravity(0, 0, -9.806, physicsClientId=self.server_id)

        self.time_step = time_step
        pb.setTimeStep(self.time_step, physicsClientId=self.server_id)
        pb.setPhysicsEngineParameter(numSolverIterations=500, physicsClientId=self.server_id)

        # load robot model
        self.robot_id = pb.loadURDF(
            str(ROOT / "models/digit/digit-v3-armfixed-springfixed.urdf"),
            [0, 0, 1.033634],
            [0, 0, 0, 1],
            useFixedBase=False,
            physicsClientId=self.server_id,
        )

        self.num_joints = pb.getNumJoints(self.robot_id, physicsClientId=self.server_id)
        self.jointNameToId = {}
        for i in range(self.num_joints):
            jointInfo = pb.getJointInfo(self.robot_id, i, physicsClientId=self.server_id)
            self.jointNameToId[jointInfo[1].decode("UTF-8")] = jointInfo[0]

        # assign joint positions and velocities
        if qpos_initial_filename != "":
            init_pos = []
            with open(qpos_initial_filename, "r") as file:
                for line in file:
                    init_pos.append(float(line.strip()))
            init_pos = np.array(init_pos)
            movable = [
                i
                for i in range(self.num_joints)
                if pb.getJointInfo(self.robot_id, i, physicsClientId=self.server_id)[2]
                != pb.JOINT_FIXED
            ]
            if init_pos.shape != (6 + len(movable),) or not np.isfinite(init_pos).all():
                raise ValueError("PyBullet pose requires xyz/rpy and each movable joint position")
            j = 0
            for i in range(self.num_joints):
                jointInfo = pb.getJointInfo(self.robot_id, i, physicsClientId=self.server_id)

                if jointInfo[2] == pb.JOINT_FIXED:
                    continue

                pb.resetJointState(
                    self.robot_id,
                    i,
                    targetValue=init_pos[j + 6],
                    targetVelocity=0.0,
                    physicsClientId=self.server_id,
                )
                j += 1

            pb.resetBasePositionAndOrientation(
                self.robot_id,
                init_pos[:3] + np.array([0, 0, 0.27]),
                pb.getQuaternionFromEuler(init_pos[3:6]),
                physicsClientId=self.server_id,
            )
            pb.resetBaseVelocity(
                self.robot_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.server_id
            )
        else:
            # hardcoded initial conditions
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-hip-roll"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-hip-yaw"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-hip-pitch"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-achilles-rod"],
                targetValue=0.0003122345,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-ach2"],
                targetValue=0.0001829400,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-knee"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-tarsus"],
                targetValue=-0.0100783606,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-toe-A"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-toe-A-rod"],
                targetValue=0.0011216684,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-A2"],
                targetValue=-0.0019827778,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-toe-B"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-toe-B-rod"],
                targetValue=-0.0009557887,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-B2"],
                targetValue=0.0029798057,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-toe-pitch"],
                targetValue=-0.0017765415,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["left-toe-roll"],
                targetValue=-0.0000806261,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-hip-roll"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-hip-yaw"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-hip-pitch"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-achilles-rod"],
                targetValue=-0.0003122345,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-ach2"],
                targetValue=0.0001829400,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-knee"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-tarsus"],
                targetValue=0.0100783606,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-toe-A"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-toe-A-rod"],
                targetValue=-0.0011216684,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-A2"],
                targetValue=-0.0019827778,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-toe-B"],
                targetValue=0.0000000000,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-toe-B-rod"],
                targetValue=0.0009557887,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-B2"],
                targetValue=0.0029798057,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-toe-pitch"],
                targetValue=0.0017765415,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )
            pb.resetJointState(
                self.robot_id,
                self.jointNameToId["right-toe-roll"],
                targetValue=0.0000806261,
                targetVelocity=0.0,
                physicsClientId=self.server_id,
            )

            pb.resetBasePositionAndOrientation(
                self.robot_id, [0, 0, 1.033634 + 1], [0, 0, 0, 1], physicsClientId=self.server_id
            )
            pb.resetBaseVelocity(
                self.robot_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.server_id
            )

        # reset arm positions (which are fixed joint for now)
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["left-shoulder-roll"],
            targetValue=-0.1506,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["left-shoulder-pitch"],
            targetValue=1.0922,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["left-shoulder-yaw"],
            targetValue=0.0017,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["left-elbow"],
            targetValue=-0.1391,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["right-shoulder-roll"],
            targetValue=0.1506,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["right-shoulder-pitch"],
            targetValue=-1.0922,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["right-shoulder-yaw"],
            targetValue=-0.0017,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )
        pb.resetJointState(
            self.robot_id,
            self.jointNameToId["right-elbow"],
            targetValue=0.1391,
            targetVelocity=0.0,
            physicsClientId=self.server_id,
        )

        # if qvel_initial_filename != '':
        #     init_vel = []
        #     with open(qvel_initial_filename, 'r') as file:
        #         for line in file:
        #             init_vel.append(float(line.strip()))
        #     init_vel = np.array(init_vel)
        #     for i in range(len(init_vel)):
        #         pb.resetJointState(self.robot_id, i, init_vel[i])

        # create close-loop constraints
        cid1 = pb.createConstraint(
            self.robot_id,
            self.jointNameToId["left-heel-spring"],
            self.robot_id,
            self.jointNameToId["left-ach2"],
            pb.JOINT_POINT2POINT,
            [0, 0, 0],
            [0.113789, -0.011056, 0.0],
            [0.260039048764136, -0.055149132747197, 0.001072511047511],
            physicsClientId=self.server_id,
        )
        pb.changeConstraint(cid1, maxForce=1e8, physicsClientId=self.server_id)

        cid2 = pb.createConstraint(
            self.robot_id,
            self.jointNameToId["left-toe-roll"],
            self.robot_id,
            self.jointNameToId["left-A2"],
            pb.JOINT_POINT2POINT,
            [0, 0, 0],
            [0.0179, -0.009551, -0.054164],
            [0.188700873535645, 0.031025632095949, 0.001961040077076],
            physicsClientId=self.server_id,
        )
        pb.changeConstraint(cid2, maxForce=1e8, physicsClientId=self.server_id)

        cid3 = pb.createConstraint(
            self.robot_id,
            self.jointNameToId["left-toe-roll"],
            self.robot_id,
            self.jointNameToId["left-B2"],
            pb.JOINT_POINT2POINT,
            [0, 0, 0],
            [-0.0181, -0.009551, -0.054164],
            [0.164841711315360, -0.030867345479882, -0.002471140022936],
            physicsClientId=self.server_id,
        )
        pb.changeConstraint(cid3, maxForce=1e8, physicsClientId=self.server_id)

        cid4 = pb.createConstraint(
            self.robot_id,
            self.jointNameToId["right-heel-spring"],
            self.robot_id,
            self.jointNameToId["right-ach2"],
            pb.JOINT_POINT2POINT,
            [0, 0, 0],
            [0.113789, 0.011056, 0],
            [0.260039048764136, 0.055149132747197, 0.001072511047511],
            physicsClientId=self.server_id,
        )
        pb.changeConstraint(cid4, maxForce=1e8, physicsClientId=self.server_id)

        cid5 = pb.createConstraint(
            self.robot_id,
            self.jointNameToId["right-toe-roll"],
            self.robot_id,
            self.jointNameToId["right-A2"],
            pb.JOINT_POINT2POINT,
            [0, 0, 0],
            [0.0179, 0.009551, -0.054164],
            [0.188700873535645, -0.031025632095949, 0.001961040077076],
            physicsClientId=self.server_id,
        )
        pb.changeConstraint(cid5, maxForce=1e8, physicsClientId=self.server_id)

        cid6 = pb.createConstraint(
            self.robot_id,
            self.jointNameToId["right-toe-roll"],
            self.robot_id,
            self.jointNameToId["right-B2"],
            pb.JOINT_POINT2POINT,
            [0, 0, 0],
            [-0.0181, 0.009551, -0.054164],
            [0.164841711315360, 0.030867345479882, -0.002471140022936],
            physicsClientId=self.server_id,
        )
        pb.changeConstraint(cid6, maxForce=1e8, physicsClientId=self.server_id)

        self.constraint_ids = [cid1, cid2, cid3, cid4, cid5, cid6]

        for i in range(self.num_joints):
            # set torque control mode for all joints (by disabling velocity control mode)
            pb.setJointMotorControl2(
                self.robot_id, i, pb.VELOCITY_CONTROL, force=0, physicsClientId=self.server_id
            )

            # reset contact checking for all links
            pb.changeDynamics(
                self.robot_id, i, contactProcessingThreshold=5e-3, physicsClientId=self.server_id
            )

        if qvel_initial_filename:
            # Velocity file: world linear/angular velocity, then movable joint rates.
            movable = [
                i
                for i in range(self.num_joints)
                if pb.getJointInfo(self.robot_id, i, physicsClientId=self.server_id)[2]
                != pb.JOINT_FIXED
            ]
            velocity = np.loadtxt(qvel_initial_filename)
            if velocity.shape != (6 + len(movable),) or not np.isfinite(velocity).all():
                raise ValueError(
                    "PyBullet velocity file has incorrect dimensions or non-finite entries"
                )
            pb.resetBaseVelocity(
                self.robot_id, velocity[:3], velocity[3:6], physicsClientId=self.server_id
            )
            for i, value in zip(movable, velocity[6:]):
                position = pb.getJointState(self.robot_id, i, physicsClientId=self.server_id)[0]
                pb.resetJointState(
                    self.robot_id, i, position, value, physicsClientId=self.server_id
                )

    # apply torques to motors and simulate one step forward
    def step(self, torque=(), control_joint_names=()):
        """
        parameters: torque:              an array of torques for each motor,
                    control_joint_names: an array of names for each motor,
        """

        if len(torque) != len(control_joint_names) or not np.isfinite(torque).all():
            raise ValueError("Invalid PyBullet torque vector")

        self.termination = False

        # Apply motor torques
        for i in range(len(torque)):
            pb.setJointMotorControl2(
                self.robot_id,
                self.jointNameToId[control_joint_names[i]],
                pb.TORQUE_CONTROL,
                force=torque[i],
                physicsClientId=self.server_id,
            )

        # Simulate one step forward
        if not self.termination:
            pb.stepSimulation(physicsClientId=self.server_id)

        self.step_id += 1
        self.simulation_time = self.step_id * self.time_step

        return self.termination

    def disconnect(self):
        pb.disconnect(self.server_id)
