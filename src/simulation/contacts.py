"""Digit support loads and unexpected contact pairs, in newtons and metres."""

import mujoco
import numpy as np

from src.simulation.mapping import body_id


class ContactAudit:
    """Record non-support pairs at every accepted Euler tick and the terminal pose."""

    def __init__(self, model: mujoco.MjModel) -> None:
        """Bind the model's world and foot bodies once, regardless of geometry order."""
        if model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
            raise ValueError("Contact timing requires the Euler integrator")
        self.model = model
        self.bodies = model.geom_bodyid.tolist()
        self.names = [model.body(i).name for i in range(model.nbody)]
        self.feet = {i for i, name in enumerate(self.names)
                     if name in {"left-foot", "right-foot", "left-toe-roll", "right-toe-roll",
                                 "left-leg.toe-roll", "right-leg.toe-roll"}}
        self.force = np.empty(6)
        self.ticks = 0
        self.events = []

    def _pairs(self, data: mujoco.MjData, *, solved: bool) -> list[dict]:
        """Sum normal forces per pair, retaining contacts without an active constraint."""
        pairs = {}
        for index, contact in enumerate(data.contact):
            a, b = self.bodies[contact.geom1], self.bodies[contact.geom2]
            if a > b:
                a, b = b, a
            if a == 0 and b in self.feet:
                continue
            if (a, b) not in pairs:
                pairs[a, b] = dict(
                    bodies=[self.names[a], self.names[b]], points=0, depth_m=0.,
                    kind="ground" if a == 0 else "self",
                    normal_n=0. if solved else None,
                )
            row = pairs[a, b]
            row["points"] += 1
            row["depth_m"] = max(row["depth_m"], -contact.dist)
            if solved and contact.efc_address >= 0:
                mujoco.mj_contactForce(self.model, data, index, self.force)
                if not np.isfinite(self.force[0]):
                    raise FloatingPointError("Non-finite contact force")
                row["normal_n"] += max(0., float(self.force[0]))
        return list(pairs.values())

    def record(self, data: mujoco.MjData) -> None:
        """Read start-of-tick contacts after speed checks, before the next forward pass."""
        pairs = self._pairs(data, solved=True)
        if pairs:
            self.events.append(dict(tick=self.ticks, pairs=pairs))
        self.ticks += 1

    def report(self, data: mujoco.MjData, preparation: int, steps: int) -> dict:
        """Check coverage and the final configuration without modifying the live simulation."""
        if self.ticks != preparation + steps:
            raise ValueError("Incomplete contact coverage")
        final = mujoco.MjData(self.model)
        final.qpos[:] = data.qpos
        mujoco.mj_fwdPosition(self.model, final)
        if final.warning.number.any():
            raise RuntimeError("MuJoCo warning in final contact check")
        terminal = self._pairs(final, solved=False)
        return dict(timestep_s=self.model.opt.timestep, preparation_ticks=preparation,
                    powered_ticks=self.ticks, events=self.events.copy(), terminal=terminal,
                    collision_free=steps > 0 and not self.events and not terminal)


class ExitPlane:
    """Test the pelvis and both toe-roll bodies at the same post-step time, in metres."""

    def __init__(self, model: mujoco.MjModel, end: float) -> None:
        """Bind a fixed world-X exit and scratch kinematics to the simulated model."""
        self.model = model
        self.end = end
        self.toes = [body_id(model, side + "-toe-roll") for side in ("left", "right")]
        self.pose = mujoco.MjData(model)

    def cleared(self, data: mujoco.MjData) -> bool:
        """Require strict clearance without changing live contacts or the integrator state."""
        if data.qpos[0] <= self.end:
            return False
        # Euler mj_step advances qpos but leaves xpos at the start of the tick.
        self.pose.qpos[:] = data.qpos
        mujoco.mj_kinematics(self.model, self.pose)
        return bool(min(self.pose.xpos[self.toes, 0]) > self.end)


class FootContactLoads:
    """Read static-world contacts on foot/toe bodies without changing simulator state."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.side_by_body = np.full(model.nbody, -1, dtype=int)
        for side, prefix in enumerate(("left", "right")):
            for suffix in ("-foot", "-toe-roll"):
                self.side_by_body[body_id(model, prefix + suffix)] = side
        self.force = np.zeros(6)

    def normal_load_n(self, model: mujoco.MjModel, data: mujoco.MjData, index: int) -> float:
        """Return the nonnegative normal force in N, or zero for an inactive constraint."""
        if data.contact[index].efc_address < 0:
            return 0.0
        mujoco.mj_contactForce(model, data, index, self.force)
        value = float(self.force[0])
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite contact force")
        return max(0.0, value)

    def read(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """Return shape (2,) nonnegative normal loads [left, right], N; flight gives zeros."""
        loads = np.zeros(2)
        for index, contact in enumerate(data.contact):
            bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
            if 0 not in bodies:
                continue
            side = self.side_by_body[bodies[1] if bodies[0] == 0 else bodies[0]]
            if side >= 0:
                loads[side] += self.normal_load_n(model, data, index)
        return loads


def record_loads(
    physics, foot: FootContactLoads, surfaces: set, zones: list, contacts: dict,
    *, width: float | None = None, latest: dict | None = None,
) -> None:
    """Record first loads above 1 N and optionally the latest support surface by foot."""
    for idx, contact in enumerate(physics.d.contact):
        if contact.geom1 in surfaces:
            other = contact.geom2
        elif contact.geom2 in surfaces:
            other = contact.geom1
        else:
            continue
        side = int(foot.side_by_body[physics.m.geom_bodyid[other]])
        if side < 0:
            continue
        if width is not None and abs(contact.pos[1]) > width / 2:
            continue
        x = float(contact.pos[0])
        for zone, lo, hi in zones:
            if not lo <= x < hi or (latest is None and (zone, side) in contacts):
                continue
            normal = foot.normal_load_n(physics.m, physics.d, idx)
            if normal > 1:
                sample = dict(
                    zone=zone, side=("left", "right")[side], t=float(physics.d.time),
                    x=x, force=normal
                )
                contacts.setdefault((zone, side), sample)
                if latest is not None:
                    latest[side] = sample
