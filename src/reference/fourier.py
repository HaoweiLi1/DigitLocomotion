"""Fourier gait references and optional world-frame straight walking feedback."""

from collections import deque

import numpy as np
from src.native import _alip as alip
from src.native import _closure as fiun
import src.robot as utils
from src.simulation.mapping import digit_sole_pose
from src.reference.alip import ControlInfeasible


class FourierReference:
    def __init__(self, balance_feedback=False, tracking_config=None, control_config=None,
                 *, history_size: int | None = 2):
        from src.control.straight import StraightLineFeedback

        if tracking_config is not None and not balance_feedback:
            raise ValueError("Straight Fourier tracking requires foot-placement feedback")
        self.tracking = (
            StraightLineFeedback(tracking_config) if tracking_config is not None else None
        )
        self.adjust_landing = None
        self.control_config = control_config
        self.coordinated_support = bool(
            control_config and control_config.get("fourier_support_coordination", False)
        )
        self.reach_saturation = bool(control_config) and "reach_saturation" in control_config
        if self.reach_saturation and control_config["reach_saturation"] != "support-height-v1":
            raise ValueError("reach_saturation must be support-height-v1")
        self.balance_feedback = balance_feedback
        self.balance = None
        self.modified_base_motion = True

        self.closure = fiun.ClosureSolver()

        self.target_position = np.zeros(utils.NUM_MOTORS)
        self.target_velocity = np.zeros(utils.NUM_MOTORS)
        self.stance_leg_output = np.zeros(1)
        self.q_base_des = np.zeros(6)  # xyz and rpy

        self.initial_target_position = np.zeros(utils.NUM_MOTORS)
        self.initial_target_velocity = np.zeros(utils.NUM_MOTORS)

        self.observation = alip.Observation()

        # assume the simulation always starts at time 0 and left stance
        self.prev_time = 0
        self.stance = utils.Stance.LEFT

        self.duration = 0.4
        self.touchdown_extension_s = 0.
        self.seeking_contact = False
        self.fourier_coefficients = []

        self.target_history = deque(maxlen=history_size)

    def initialize(
        self,
        fourier_coefficients,
        initial_target_position,
        initial_target_velocity,
        modified_base_motion=True,
        straight_com_height_min_m=None,
    ):
        fourier_coefficients = np.asarray(fourier_coefficients, dtype=np.float64)
        if (
            fourier_coefficients.ndim != 2
            or fourier_coefficients.shape[1] != 12
            or fourier_coefficients.shape[0] < 4
            or fourier_coefficients.shape[0] % 2 != 0
            or not np.isfinite(fourier_coefficients).all()
            or np.any(fourier_coefficients[-1] == 0)
        ):
            raise ValueError(
                "Expected finite Fourier coefficients (2*degree+2, 12) with nonzero frequencies"
            )
        self.prev_time = 0
        self.stance = utils.Stance.LEFT
        self.touchdown_seen = False
        self.seeking_contact = False
        self.target_history.clear()
        if self.tracking is not None:
            self.tracking.reset()

        self.fourier_coefficients = fourier_coefficients
        self.degree = int((fourier_coefficients.shape[0] - 1) / 2)

        self.initial_target_position = np.asarray(initial_target_position, dtype=np.float64).copy()
        self.initial_target_velocity = np.asarray(initial_target_velocity, dtype=np.float64).copy()
        if (
            self.initial_target_position.shape not in ((12,), (20,))
            or self.initial_target_velocity.shape != self.initial_target_position.shape
            or not np.isfinite(self.initial_target_position).all()
            or not np.isfinite(self.initial_target_velocity).all()
        ):
            raise ValueError("Expected matching finite initial motor vectors of length 12 or 20")

        self.modified_base_motion = modified_base_motion or self.balance_feedback
        self.balance = None
        if self.balance_feedback:
            from src.reference.balance import FourierBalance

            reach = (self.control_config or {}).get("fourier_step_reach_m")
            if reach is not None and (self.tracking is None or not self.coordinated_support):
                raise ValueError("Planar step reach requires coordinated straight Fourier")
            if self.reach_saturation and (self.tracking is None or not self.coordinated_support):
                raise ValueError("Reach saturation requires coordinated straight Fourier")
            if self.tracking is None:
                self.balance = FourierBalance()
            else:
                import json
                from src.paths import CONFIGS

                control = self.control_config or json.loads(
                    (CONFIGS / "walking_pd.json").read_text()
                )
                parameters = control["walking_parameters"]
                if straight_com_height_min_m is None:
                    straight_com_height_min_m = json.loads(
                        (CONFIGS / "fourier.json").read_text()
                    )["straight_com_height_min_m"]
                self.duration = parameters["time_step_period_"]
                self.balance = FourierBalance(
                    height=parameters["zH_"], step_width=parameters["step_width_"],
                    clearance=parameters["z_clearance_"], cartesian=True,
                    height_min=None if self.coordinated_support else straight_com_height_min_m,
                    coupled_stance=self.coordinated_support,
                    height_transition_seconds=control.get("fourier_height_transition_seconds", 0.0),
                    step_reach_m=reach,
                    reach_saturation=self.reach_saturation,
                )

    def fourier_kernel(self, t, w, degree):
        # ddF = a0 +
        #       a1*cos(  w*t) + b1*sin(  w*t) +
        #       a2*cos(2*w*t) + b2*sin(2*w*t) +
        #       a3*cos(3*w*t) + b3*sin(3*w*t) +
        #       ...

        F = np.zeros((1, 2 * degree + 1))
        dF = np.zeros((1, 2 * degree + 1))
        ddF = np.zeros((1, 2 * degree + 1))

        ddF[0, 0] = 1
        dF[0, 0] = t
        F[0, 0] = t**2 / 2

        for i in range(1, degree + 1):
            siniwt = np.sin(i * w * t)
            cosiwt = np.cos(i * w * t)

            ddF[0, 2 * i - 1] = cosiwt
            ddF[0, 2 * i] = siniwt

            iw = i * w
            dF[0, 2 * i - 1] = siniwt / iw
            dF[0, 2 * i] = -cosiwt / iw

            iw2 = iw**2
            F[0, 2 * i - 1] = -cosiwt / iw2
            F[0, 2 * i] = -siniwt / iw2

        return F, dF, ddF

    def switch_stance(self, data):
        new_data = np.zeros(data.shape)

        # swap the left and right leg
        new_data[0:6] = data[6:12]
        new_data[6:12] = data[0:6]

        # # swap the left and right arm
        # new_data[12:16] = data[16:20]
        # new_data[16:20] = data[12:16]

        new_data = -new_data

        return new_data

    def _step_time(self, m, d) -> float:
        """Return seconds into the step, allowing bounded late transfer on missing contact."""
        time = d.time - self.prev_time
        duration = self.duration
        if self.touchdown_extension_s and self.balance.stance is not None:
            # A loaded foot can briefly unload after impact. Do not seek the ground twice.
            if time >= .75 * duration and not self.touchdown_seen:
                incoming = 1 if self.stance == utils.Stance.LEFT else 0
                self.touchdown_seen = self.balance.loads.read(m, d)[incoming] >= 20.
            late = time - duration
            if late >= -1e-12 and time < 2 * duration:
                if not self.touchdown_seen and late < self.touchdown_extension_s - 1e-12:
                    self.balance.search_s = max(0., late)
                    self.seeking_contact = True
                    return duration
                if self.seeking_contact or not self.touchdown_seen:
                    duration += min(self.touchdown_extension_s, max(0., late))
        # Carry fractional time through boundaries, including skipped whole steps.
        switches = int(np.floor((time + 1e-12) / duration))
        if switches:
            self.prev_time += switches * duration
            self.touchdown_seen = False
            if self.seeking_contact:
                self.balance.search_s = 0.
                self.seeking_contact = False
            time = max(0.0, d.time - self.prev_time)
            if switches % 2:
                self.stance = (
                    utils.Stance.RIGHT if self.stance == utils.Stance.LEFT else utils.Stance.LEFT
                )
        return time

    def targets(self, physics, command) -> tuple:
        """Return measured and target motor motion and the support leg."""
        _, q, dq, qd, dqd, stance, _, _ = self.update(physics.m, physics.d, command)
        return q, dq, qd.copy(), dqd.copy(), int(stance[0])

    def update(self, m, d, desired_velocity=(0.0, 0.0)):
        """
        parameters: m: mujoco.MjModel,
                    d: mujoco.MjData,
        """

        # Convert mujoco data to llapi data
        self.observation = utils.read_mujoco(m, d, self.observation)

        if not np.isfinite(d.time) or d.time < self.prev_time or self.duration <= 0:
            raise ValueError("Invalid or reset simulation time; initialize the Fourier reference")
        time = self._step_time(m, d)

        motor_position = self.observation.motor.position
        motor_velocity = self.observation.motor.velocity

        if self.tracking is None:
            # compute reference motion as Fourier curves
            for i in range(utils.NUM_MOTORS - 8):
                F, dF, ddF = self.fourier_kernel(
                    time, self.fourier_coefficients[-1, i], self.degree
                )
                F0, dF0, _ = self.fourier_kernel(0, self.fourier_coefficients[-1, i], self.degree)

                qd_d_raw = np.dot(dF, self.fourier_coefficients[0:-1, i]).item()
                qd_d_raw0 = np.dot(dF0, self.fourier_coefficients[0:-1, i]).item()
                self.target_velocity[i] = qd_d_raw + (self.initial_target_velocity[i] - qd_d_raw0)

                qd_raw = (
                    np.dot(F, self.fourier_coefficients[0:-1, i]).item()
                    + (self.initial_target_velocity[i] - qd_d_raw0) * time
                )
                qd_raw0 = np.dot(F0, self.fourier_coefficients[0:-1, i]).item()
                self.target_position[i] = qd_raw + (self.initial_target_position[i] - qd_raw0)

            # the desired trajectory is only computed for the left stance
            # needs to some conversion when it's right stance
            if self.stance == utils.Stance.RIGHT:
                self.target_position = self.switch_stance(self.target_position)
                self.target_velocity = self.switch_stance(self.target_velocity)

        else:
            self.target_position[:] = motor_position
            self.target_velocity[:] = 0
            self.target_position[[1, 4, 5, 7, 10, 11]] = 0

        # modified for base orientation
        if self.modified_base_motion:
            base_roll, base_pitch, base_yaw = utils.quaternion_to_euler(
                self.observation.base.orientation.w,
                self.observation.base.orientation.x,
                self.observation.base.orientation.y,
                self.observation.base.orientation.z,
            )
            wx, wy, wz = self.observation.base.angular_velocity
            base_roll_dot = wx + np.tan(base_pitch) * (
                np.sin(base_roll) * wy + np.cos(base_roll) * wz
            )
            base_pitch_dot = np.cos(base_roll) * wy - np.sin(base_roll) * wz

            if self.stance == utils.Stance.LEFT:
                self.target_position[utils.Motor.LEFT_HIP_ROLL.value] = (
                    -base_roll + motor_position[utils.Motor.LEFT_HIP_ROLL.value]
                )
                self.target_position[utils.Motor.LEFT_HIP_PITCH.value] = (
                    base_pitch + motor_position[utils.Motor.LEFT_HIP_PITCH.value]
                )
                self.target_velocity[utils.Motor.LEFT_HIP_ROLL.value] = (
                    -base_roll_dot + motor_velocity[utils.Motor.LEFT_HIP_ROLL.value]
                )
                self.target_velocity[utils.Motor.LEFT_HIP_PITCH.value] = (
                    base_pitch_dot + motor_velocity[utils.Motor.LEFT_HIP_PITCH.value]
                )
            else:
                self.target_position[utils.Motor.RIGHT_HIP_ROLL.value] = (
                    -base_roll + motor_position[utils.Motor.RIGHT_HIP_ROLL.value]
                )
                self.target_position[utils.Motor.RIGHT_HIP_PITCH.value] = (
                    -base_pitch + motor_position[utils.Motor.RIGHT_HIP_PITCH.value]
                )
                self.target_velocity[utils.Motor.RIGHT_HIP_ROLL.value] = (
                    -base_roll_dot + motor_velocity[utils.Motor.RIGHT_HIP_ROLL.value]
                )
                self.target_velocity[utils.Motor.RIGHT_HIP_PITCH.value] = (
                    -base_pitch_dot + motor_velocity[utils.Motor.RIGHT_HIP_PITCH.value]
                )

        yaw_correction = 0.0
        if self.tracking is not None:
            desired_velocity, yaw_correction = self.tracking.update(
                float(d.time), d.qpos, d.qvel, desired_velocity,
            )
            side = -1 if self.stance == utils.Stance.LEFT else 1
            self.target_position[[1, 7]] = [side * yaw_correction, -side * yaw_correction]
            self.target_velocity[[1, 7]] = 0
        if self.tracking is not None and self.coordinated_support:
            phase = time / self.duration
            blend = 0.5 * (1 - np.cos(np.pi * phase))
            blend_rate = 0.5 * np.pi / self.duration * np.sin(np.pi * phase)
            if self.balance.stance != side:
                self.start_tilt = np.array([base_roll, base_pitch])
                self.start_yaw = motor_position[[1, 7]].copy()
            st_motor = 0 if side == -1 else 6
            sign = 1 if side == -1 else -1
            tilt = (1 - blend) * self.start_tilt
            self.target_position[st_motor] += tilt[0]
            self.target_position[st_motor + 2] -= sign * tilt[1]
            self.target_velocity[st_motor] -= blend_rate * self.start_tilt[0]
            self.target_velocity[st_motor + 2] += sign * blend_rate * self.start_tilt[1]
            yaw_target = self.target_position[[1, 7]].copy()
            self.target_position[[1, 7]] = (1 - blend) * self.start_yaw + blend * yaw_target
            self.target_velocity[[1, 7]] = blend_rate * (yaw_target - self.start_yaw)
        if self.balance is not None:
            side = -1 if self.stance == utils.Stance.LEFT else 1
            self.balance.apply(
                m,
                d,
                self.target_position,
                self.target_velocity,
                side,
                time / self.duration,
                self.duration,
                desired_velocity,
            )

        if self.adjust_landing is not None:
            # Close the chain using the same motor targets that the tracker will receive.
            self.adjust_landing(float(d.time), side, self.target_position, self.target_velocity)

        # add arm reference motion, which are constant
        self.target_position[12] = -0.15
        self.target_position[13] = 1.1
        self.target_position[14] = 0
        self.target_position[15] = -0.145

        self.target_position[16] = 0.15
        self.target_position[17] = -1.1
        self.target_position[18] = 0
        self.target_position[19] = 0.145

        self.target_velocity[12:20] = 0

        self.target_history.append(self.target_position.copy())

        if self.stance == utils.Stance.LEFT:
            self.stance_leg_output[0] = -1
            stance_side = "left"
        else:
            self.stance_leg_output[0] = 1
            stance_side = "right"
        stance_R, stance_p = digit_sole_pose(m, d, stance_side)
        # use solve to get reference base motion
        q_in = np.zeros(36)
        q_in[[6, 7, 8, 11, 13, 16, 21, 22, 23, 26, 28, 31]] = self.target_position[:12]
        q_out = np.zeros(36)

        # Solve about the stance sole: beyond 128 m one ulp of world position exceeds the
        # solver's 1e-14 residual tolerance.
        try:
            self.closure.solve(
                q_out, self.stance_leg_output, stance_R.reshape(9).copy(), np.zeros(3), q_in
            )
        except fiun.FourierResidualError as exc:
            raise ControlInfeasible(str(exc)) from exc

        self.q_base_des = q_out[0:6].copy()
        self.q_base_des[:3] += stance_p
        # The closed-chain model uses Rx*Ry*Rz; exported base angles use Rz*Ry*Rx.
        roll, pitch, yaw = q_out[3:6]
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rotation = (
            np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        )
        self.q_base_des[3:] = [
            np.arctan2(rotation[2, 1], rotation[2, 2]),
            np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)),
            np.arctan2(rotation[1, 0], rotation[0, 0]),
        ]

        q_base = np.zeros(6)
        q_base[:3] = self.observation.base.translation
        q_base[3], q_base[4], q_base[5] = utils.quaternion_to_euler(
            self.observation.base.orientation.w,
            self.observation.base.orientation.x,
            self.observation.base.orientation.y,
            self.observation.base.orientation.z,
        )

        return (
            self.observation,
            motor_position,
            motor_velocity,
            self.target_position,
            self.target_velocity,
            self.stance_leg_output,
            q_base,
            self.q_base_des,
        )
