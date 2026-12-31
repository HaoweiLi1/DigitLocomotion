"""World-frame force pulses timed to the gait phase and aligned to control decisions."""

from dataclasses import dataclass

import mujoco
import numpy as np


def gait_phase(env) -> float:
    """Elapsed fraction of the current step on the task's stance clock and live step period."""
    period = env.gait.duration
    return float((env.physics.d.time - env.stance_start_time) / period)


@dataclass(frozen=True)
class PhasedPush:
    """A constant world-frame force in newtons at a body's centre of mass, timed to the gait.

    The push starts at the first control decision at or after ``after_s`` at which the support
    leg is ``stance`` (-1 left, 1 right) and the step phase has just reached ``phase``. It
    holds for ``duration_steps`` decisions.
    """

    after_s: float
    stance: int
    phase: float
    duration_steps: int
    force_world_n: tuple[float, float, float]
    body: str = "base"

    def __post_init__(self):
        force = np.asarray(self.force_world_n, dtype=np.float64)
        if (
            not np.isfinite(self.after_s)
            or self.stance not in (-1, 1)
            or not 0 <= self.phase < 1
            or type(self.duration_steps) is not int
            or self.duration_steps <= 0
            or force.shape != (3,)
            or not np.isfinite(force).all()
        ):
            raise ValueError(
                "A phased push needs a start time, a support leg, a phase in [0, 1), "
                "a positive decision count and three finite force components in N"
            )
        object.__setattr__(self, "force_world_n", tuple(float(value) for value in force))


class PushedSteps:
    """Step any core task environment while delivering one phase-timed push.

    The force acts through MuJoCo ``xfrc_applied`` for the physics steps of each pushed
    decision; the previous external wrench returns afterwards, including on failure.
    ``start_s``, ``start_phase`` and ``end_s`` record the delivery and ``impulse_world_ns``
    the delivered impulse. The policy does not observe the push.
    """

    def __init__(self, env, push: PhasedPush):
        self.env, self.push = env, push
        self.body = mujoco.mj_name2id(env.physics.m, mujoco.mjtObj.mjOBJ_BODY, push.body)
        if self.body <= 0:
            raise ValueError("A push targets an existing robot body, not the world")
        self.remaining = None
        self.start_s = self.start_phase = self.end_s = None
        self.start_lateral_m = None
        self.impulse_world_ns = np.zeros(3)
        self.previous = (env.stance, gait_phase(env))

    def step(self, action):
        """Apply one task action; return the environment's (state, reward, done)."""
        env, push = self.env, self.push
        data = env.physics.d
        current = (env.stance, gait_phase(env))
        if (
            self.remaining is None
            and data.time >= push.after_s - 1e-9
            and current[0] == push.stance
            and current[1] >= push.phase
            and (self.previous[0] != current[0] or self.previous[1] < push.phase)
        ):
            self.remaining = push.duration_steps
            self.start_s, self.start_phase = float(data.time), current[1]
            self.start_lateral_m = float(data.qpos[1] - env.initial_xyz[1])
        self.previous = current
        if not self.remaining:
            return env.step(action)
        previous = data.xfrc_applied[self.body].copy()
        try:
            data.xfrc_applied[self.body, :3] += push.force_world_n
            result = env.step(action)
        finally:
            data.xfrc_applied[self.body] = previous
        self.impulse_world_ns += (
            np.asarray(push.force_world_n) * env.last_info["elapsed_step_seconds"]
        )
        self.remaining -= 1
        if not self.remaining or result[2]:
            self.remaining, self.end_s = 0, float(data.time)
        return result


class TrainingPulses:
    """Deliver independent scheduled pulses, recording skipped slots and measured impulses."""

    def __init__(self, env, pushes: list[PhasedPush]):
        """Start monitoring the filtered planar error at reset."""
        self.env = env
        self.events = [PushedSteps(env, push) for push in pushes]
        self.skips = {}
        self.settled_s = 0.
        self.index = 0

    def step(self, action: np.ndarray) -> tuple:
        """Require two settled seconds at arming and allow one second for a crossing."""
        env = self.env
        time = env.physics.d.time
        target = env
        if self.index < len(self.events):
            event = self.events[self.index]
            delay = time - event.push.after_s
            if delay < -1e-9:
                event.previous = (env.stance, gait_phase(env))
            elif event.start_s is None and (
                delay > 1 + 1e-9 or (delay < 1e-9 and self.settled_s < 2 - 1e-9)
            ):
                self.skips[self.index] = "missed_crossing" if delay > 1 else "unsettled"
                self.index += 1
            else:
                target = event
        result = target.step(action)
        if target is not env and target.end_s is not None:
            self.index += 1
        if np.linalg.norm(env.last_info["filtered_velocity_error"]) <= .15:
            self.settled_s += env.last_info["elapsed_step_seconds"]
        else:
            self.settled_s = 0.
        return result

    def report(self) -> list[dict]:
        """Count only full pulses as delivered, even on terminal decisions."""
        rows = []
        for index, event in enumerate(self.events):
            status = self.skips.get(index, "terminated_before_delivery")
            if event.start_s is not None:
                duration = event.push.duration_steps * self.env.control_dt
                full = event.end_s is not None and event.end_s - event.start_s >= duration - 1e-9
                status = "delivered" if full else "partial"
            rows.append(dict(**vars(event.push), status=status, start_s=event.start_s,
                             start_phase=event.start_phase, end_s=event.end_s,
                             impulse_world_ns=event.impulse_world_ns.tolist()))
        return rows
