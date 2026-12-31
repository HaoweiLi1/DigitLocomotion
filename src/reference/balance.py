"""LIP foot placement with legacy joint curves or phase-based Fourier swing height."""

import math
import mujoco
import numpy as np
from src.native import _alip as alip
from src import robot as utils
from src.reference.alip import ControlInfeasible
from src.simulation.contacts import FootContactLoads


def _limit_planar_step(landing: np.ndarray, reach_m: float) -> None:
    """Limit a stance-relative landing in metres, preserving lateral support first."""
    landing[1] = np.clip(landing[1], -reach_m, reach_m)
    sagittal = math.sqrt(max(0.0, reach_m**2 - landing[1]**2))
    landing[0] = np.clip(landing[0], -sagittal, sagittal)


def _swing_arc(
    phase: float, period_s: float, lift_m: float, landing_m: float,
) -> tuple[float, float]:
    """Return the outward swing offset (m) and phase-driven rate (m/s) at fixed amplitudes."""
    if 0. < phase < .25:
        amplitude, start = lift_m, 0.
    elif .75 < phase < 1.:
        amplitude, start = landing_m, .75
    else:
        return 0., 0.
    angle = 4. * math.pi * (phase - start)
    rate = amplitude * 4. * math.pi / period_s * math.sin(2. * angle)
    return amplitude * math.sin(angle) ** 2, rate


class FourierBalance:
    def __init__(self, height=0.95, step_width=0.3, clearance=0.1, cartesian=False,
                 height_min=None, coupled_stance=False, height_transition_seconds=0.0,
                 step_reach_m=None, reach_saturation=False):
        """Plan in the stance-heading frame; optional COM-height interval is in metres.

        A height interval retains the commanded stance orientation in IK. Without it, the
        historical Cartesian solver retains its measured-pose and coupled-pitch contract.
        Reach saturation issues the nearest checked pose when the coordinated solve stops on
        a knee bound: a bounded support knee is held without the COM-height row, and a bounded
        swing knee moves the swing xy target back toward the measured foot.
        """
        if height_min is not None and (
            not cartesian or not np.isfinite([height_min, height]).all()
            or not 0 < height_min < height
        ):
            raise ValueError("Cartesian height interval requires 0 < height_min < height")
        if coupled_stance and (not cartesian or height_min is not None):
            raise ValueError("Coordinated support requires a Cartesian constant-height task")
        if not np.isfinite(height_transition_seconds) or height_transition_seconds < 0:
            raise ValueError("Height transition duration must be finite and nonnegative")
        if height_transition_seconds and (not cartesian or height_min is not None):
            raise ValueError("Height transition requires a Cartesian constant-height task")
        self.height_transition_seconds = height_transition_seconds
        if step_reach_m is not None and (
            not cartesian or not np.isfinite(step_reach_m) or step_reach_m <= 0.1
        ):
            raise ValueError("Planar Cartesian step reach must exceed 0.1 m")
        if reach_saturation and not coupled_stance:
            raise ValueError("Reach saturation requires the coordinated Cartesian task")
        self.reach_saturation = reach_saturation
        self.reach_saturation_steps = 0  # Physics ticks issued from a saturated solve.
        self.step_reach_m = step_reach_m
        self.min_step_width_m = .1
        self.lift_arc_m = self.landing_arc_m = 0.
        self.capture_max_width_m = 0.
        self.initial_height = None
        self.coupled_stance = coupled_stance
        self.height = height
        self.height_min = height_min
        self.step_width = step_width
        self.clearance = clearance
        self.search_s = 0.
        self.cartesian = cartesian
        self.model = None
        self.stance = None
        self.last_residual = 0.0

    def apply(self, m, d, qd, dqd, stance, phase, period, velocity):
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError("Expected two finite desired velocities")
        if self.model is not m:
            names = [
                side + "-" + name
                for side in ("left", "right")
                for name in (
                    "hip-roll",
                    "hip-yaw",
                    "hip-pitch",
                    "knee",
                    "shin",
                    "tarsus",
                    "toe-pitch",
                    "toe-roll",
                    "shoulder-roll",
                    "shoulder-pitch",
                    "shoulder-yaw",
                    "elbow",
                )
            ]
            joints = [utils.digit_id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
            self.joint_names = names
            self.loads = FootContactLoads(m)
            self.qadr, self.vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
            self.joint_bounds = m.jnt_range[joints].copy()
            self.joint_bounds[~m.jnt_limited[joints].astype(bool)] = [-np.inf, np.inf]
            self.feet = [
                utils.digit_id(m, mujoco.mjtObj.mjOBJ_BODY, side + "-toe-pitch")
                for side in ("left", "right")
            ]
            self.model = m
        roll, pitch, yaw = utils.quaternion_to_euler(*d.qpos[3:7])
        wx, wy, wz = d.qvel[3:6]
        roll_rate = wx + math.tan(pitch) * (math.sin(roll) * wy + math.cos(roll) * wz)
        pitch_rate = math.cos(roll) * wy - math.sin(roll) * wz
        yaw_rate = (math.sin(roll) * wy + math.cos(roll) * wz) / math.cos(pitch)
        q = np.r_[d.qpos[:3], yaw, pitch, roll, d.qpos[self.qadr]]
        v = np.r_[d.qvel[:3], yaw_rate, pitch_rate, roll_rate, d.qvel[self.vadr]]
        st, sw = (6, 18) if stance == -1 else (18, 6)
        sw_motor = 6 if stance == -1 else 0
        if stance != self.stance:
            self.heading = q[3] - q[st + 1]
            c, s = math.cos(self.heading), math.sin(self.heading)
            self.rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            measured = alip.walking_kinematics(q, self.heading, stance)[0]
            self.start = measured[:3]
            if self.initial_height is None:
                self.initial_height = float(measured[3])
            self.stance = stance

        com, Jcom = alip.com_kinematics(q)
        com_velocity = self.rotation.T @ (Jcom @ v)
        stance_position = d.xpos[self.feet[0 if stance == -1 else 1]]
        relative = self.rotation.T @ (com - stance_position)
        height, height_rate = self.height, 0.0
        if self.height_transition_seconds and d.time < self.height_transition_seconds:
            phase_height = float(d.time) / self.height_transition_seconds
            blend_height = 0.5 * (1 - math.cos(math.pi * phase_height))
            height = self.initial_height + blend_height * (self.height - self.initial_height)
            height_rate = (0.5 * math.pi / self.height_transition_seconds
                           * math.sin(math.pi * phase_height)
                           * (self.height - self.initial_height))
        omega = math.sqrt(9.81 / height)
        remaining = (1 - phase) * period
        c, s = math.cosh(omega * remaining), math.sinh(omega * remaining)
        end_position = c * relative[:2] + s / omega * com_velocity[:2]
        end_velocity = omega * s * relative[:2] + c * com_velocity[:2]
        cp, sp = math.cosh(omega * period), math.sinh(omega * period)
        desired = (self.rotation.T @ np.r_[velocity, 0.0])[:2]
        desired[1] -= stance * 0.5 * self.step_width * omega * sp / (1 + cp)
        landing = end_position - (desired - cp * end_velocity) / (omega * sp)
        if self.capture_max_width_m:
            # Preserve the periodic orbit and capture excess velocity over multiple steps.
            nominal = desired[1] + stance * self.step_width * omega * sp / (1 + cp)
            landing[1] -= (cp / sp - 1) / omega * (end_velocity[1] - nominal)
        landing[0] = np.clip(landing[0], -0.7, 0.7)
        landing[1] = stance * np.clip(
            abs(landing[1]), self.min_step_width_m, self.capture_max_width_m or .6
        )
        if self.step_reach_m is not None:
            _limit_planar_step(landing, self.step_reach_m)
        blend = 0.5 * (1 - math.cos(math.pi * phase))
        blend_rate = 0.5 * math.pi / period * math.sin(math.pi * phase)

        # Keep the Fourier stance motion and swing height. Correct swing x/y.
        nominal = q.copy()
        coordinates = [6, 7, 8, 9, 18, 19, 20, 21]
        motors = [0, 1, 2, 3, 6, 7, 8, 9]
        nominal[coordinates] = qd[motors]
        nominal[[10, 22]] = 0
        nominal[[11, 23]] = -nominal[[9, 21]]
        rates = v.copy()
        rates[coordinates] = dqd[motors]
        rates[[10, 22]] = 0
        rates[[11, 23]] = -rates[[9, 21]]
        y, J = alip.walking_kinematics(nominal, self.heading, stance)
        target = np.r_[(1 - blend) * self.start[:2] + blend * landing, y[2]]
        target_rate = np.r_[blend_rate * (landing - self.start[:2]), (J @ rates)[2]]
        if self.lift_arc_m or self.landing_arc_m:
            # The nominal blend lies in the disk spanning both endpoint radii.
            # Reserve the remaining reach for the arc without moving either endpoint.
            radius = max(math.hypot(*self.start[:2]), math.hypot(*landing))
            room = max(0., self.step_reach_m - radius)
            offset, rate = _swing_arc(phase, period, min(room, self.lift_arc_m),
                                      min(room, self.landing_arc_m))
            target[1] += stance * offset
            target_rate[1] += stance * rate
        indices = [sw, sw + 2, sw + 3]
        if self.cartesian:
            # A phase harmonic has explicit touchdown height; the fourth output controls COM
            # height instead of inheriting an unrelated fixed stance-knee trajectory.
            swing_height = (1 - blend) * self.start[2] + self.clearance * math.sin(math.pi * phase)
            swing_height_rate = (-blend_rate * self.start[2]
                                 + self.clearance * math.pi / period * math.cos(math.pi * phase))
            if self.search_s:
                # Continue the terminal vertical velocity while the horizontal phase is held.
                swing_height += self.search_s * swing_height_rate
            target = np.r_[target[:2], swing_height, height]
            target_rate = np.r_[target_rate[:2], swing_height_rate, height_rate]
            if self.height_min is None and not self.coupled_stance:
                nominal, rates = q.copy(), v.copy()
            nominal[[10, 22]], rates[[10, 22]] = 0, 0
            indices.append(st + 3)
        projection = np.eye(30)[:, indices]
        projection[sw + 5, 2] = -1
        if self.cartesian:
            projection[st + 5, 3] = -1
            if self.height_min is None and not self.coupled_stance:
                projection[st + 2, 3] = 0.5
        stance_pitch = nominal[st + 2]
        stance_pitch_rate = rates[st + 2] - 0.5 * v[st + 3]
        if self.coupled_stance:
            # Knee extension preserves the virtual support-leg direction when the hip
            # follows half its angle change. Apply the same relation to issued targets.
            projection[st + 2, 3] = 0.5
        dimensions = len(indices)

        def limits():
            """Return the clip bounds of the IK joints, in radians."""
            bounds = self.joint_bounds[np.asarray(indices) - 6].copy()
            if self.coupled_stance:
                hip_bounds = self.joint_bounds[st + 2 - 6]
                knee_bounds = q[st + 3] + 2 * (hip_bounds - stance_pitch)
                bounds[3, 0] = max(bounds[3, 0], knee_bounds[0])
                bounds[3, 1] = min(bounds[3, 1], knee_bounds[1])
                if bounds[3, 0] > bounds[3, 1]:
                    raise ControlInfeasible("Fourier support hip/knee bounds do not intersect")
            return bounds

        def solve(pose, goal, count):
            """Solve the first `count` task rows with the first `count` IK joints in `pose`.

            Return convergence, the task Jacobian and its reduction at the final pose.
            """
            columns = indices[:count]
            for iteration in range(21):
                if self.cartesian:
                    pose[[sw + 5, st + 5]] = -pose[[sw + 3, st + 3]]
                    if self.coupled_stance:
                        pose[st + 2] = stance_pitch + 0.5 * (pose[st + 3] - q[st + 3])
                    if self.height_min is None and not self.coupled_stance:
                        pose[st + 2] = q[st + 2] + 0.5 * (pose[st + 3] - q[st + 3])
                y, J = alip.walking_kinematics(pose, self.heading, stance)
                error = y[:count] - goal[:count]
                if self.height_min is not None:
                    # Foot xyz remains an equality. Inside the height interval there is no
                    # height task; use the same inactive row in position and velocity solves.
                    error[3] = y[3] - np.clip(y[3], self.height_min, self.height)
                    if self.height_min <= y[3] <= self.height:
                        J = J.copy()
                        J[3] = 0
                reduced = J[:count] @ projection[:, :count]
                self.last_residual = float(max(abs(error)))
                if self.last_residual < 1e-5:
                    return True, J, reduced
                if iteration == 20:
                    return False, J, reduced
                delta = np.linalg.lstsq(reduced, error, rcond=None)[0]
                delta *= min(1.0, 0.1 / max(abs(delta)))
                pose[columns] -= delta
                if self.cartesian:
                    bounds = limits()[:count]
                    pose[columns] = np.clip(pose[columns], bounds[:, 0], bounds[:, 1])
                pose[sw + 5] = -pose[sw + 3]

        seed = nominal.copy() if self.reach_saturation else None
        count, hold_swing = dimensions, False
        converged, J, reduced = solve(nominal, target, dimensions)
        if not converged:
            active_limits = []
            if self.cartesian:
                for index in indices:
                    lower, upper = self.joint_bounds[index - 6]
                    if nominal[index] == lower:
                        active_limits.append(f"{self.joint_names[index - 6]}:lower")
                    elif nominal[index] == upper:
                        active_limits.append(f"{self.joint_names[index - 6]}:upper")
            failure = ControlInfeasible(
                f"Fourier balance IK did not converge: residual={self.last_residual:.6g}, "
                f"target={target.tolist()}, active_limits={active_limits}, "
                f"stance={stance}, phase={phase:.6g}"
            )
            if not self.reach_saturation:
                raise failure
            bounds = limits()

            def bounded(pose, column):
                return bool(np.any(pose[indices[column]] == bounds[column]))

            def held_support(pose, goal):
                """Hold a bounded support knee and solve the swing-foot rows from the seed."""
                if not bounded(pose, 3):
                    return pose, None
                knee = pose[st + 3]
                pose = seed.copy()
                pose[st + 3] = knee
                converged, J, reduced = solve(pose, goal, 3)
                return pose, (pose, 3, J, reduced, self.last_residual) if converged else None

            last, result = held_support(nominal, target)
            if result is None:
                if not bounded(last, 2):
                    raise failure
                hold_swing = True
                measured = alip.walking_kinematics(q, self.heading, stance)[0][:2]

                def candidate(part):
                    """Check the swing xy target at one fraction of the request."""
                    goal = target.copy()
                    goal[:2] = measured + part * (target[:2] - measured)
                    pose = seed.copy()
                    converged, J, reduced = solve(pose, goal, dimensions)
                    if converged:
                        return pose, dimensions, J, reduced, self.last_residual
                    return held_support(pose, goal)[1]

                result = candidate(0.0)
                if result is None:
                    raise failure
                lower, upper = 0.0, 1.0
                # Six bisections keep the largest checked fraction of the request.
                for _ in range(6):
                    part = 0.5 * (lower + upper)
                    trial = candidate(part)
                    if trial is None:
                        upper = part
                    else:
                        lower, result = part, trial
            nominal, count, J, reduced, self.last_residual = result
            self.reach_saturation_steps += 1
        fixed = rates.copy()
        fixed[indices] = 0
        fixed[sw + 5] = 0
        if self.cartesian:
            fixed[st + 5] = 0
            if self.height_min is None and not self.coupled_stance:
                fixed[st + 2] = v[st + 2] - 0.5 * v[st + 3]
        if self.coupled_stance:
            fixed[st + 2] = stance_pitch_rate
        if count == dimensions and not hold_swing:
            solved = np.linalg.lstsq(reduced, target_rate - J[:dimensions] @ fixed, rcond=None)[0]
            if not np.isfinite(solved).all():
                raise FloatingPointError("Non-finite Fourier balance velocity")
            if max(abs(reduced @ solved + J[:dimensions] @ fixed - target_rate)) > 1e-8:
                raise ControlInfeasible("Fourier balance velocity is not attainable")
        else:
            # Held knees get zero rate. The other joints fit the kept rows in least squares;
            # a held support knee alone leaves a square system with the exact-rate tolerance.
            free = [column for column in range(count) if column != 2 or not hold_swing]
            kept_rate = target_rate[:count] - J[:count] @ fixed
            solved = np.zeros(dimensions)
            solved[free] = np.linalg.lstsq(reduced[:, free], kept_rate, rcond=None)[0]
            if not np.isfinite(solved).all():
                raise FloatingPointError("Non-finite Fourier balance velocity")
            if not hold_swing and max(abs(reduced @ solved[:count] - kept_rate)) > 1e-8:
                raise ControlInfeasible("Fourier balance velocity is not attainable")
        selected = [sw_motor, sw_motor + 2, sw_motor + 3]
        if self.cartesian:
            selected.append(3 if stance == -1 else 9)
        qd[selected], dqd[selected] = nominal[indices], solved

        if self.coupled_stance:
            motor = 2 if stance == -1 else 8
            qd[motor] = nominal[st + 2]
            dqd[motor] = stance_pitch_rate + 0.5 * solved[3]
