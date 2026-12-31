"""MuJoCo simulation with checked, transactional torque application."""

from src import robot
from src.paths import ROOT
from contextlib import contextmanager
import copy
import numbers
from pathlib import Path
import mujoco
import numpy as np
from src.simulation.contacts import ContactAudit
from src.simulation.mapping import digit_id
from src.simulation.terrain import Terrain


# Compiled flat-ground models by file identity inside `shared_flat_models`; None outside it.
_FLAT_MODELS = None


@contextmanager
def shared_flat_models():
    """Within the block, flat-ground simulations of one model file share its compiled model.

    Stepping reads the model and never writes it. A process forked inside the block keeps
    the shared model, so environment workers add no compiled copy of their own.
    """
    global _FLAT_MODELS
    previous, _FLAT_MODELS = _FLAT_MODELS, {}
    try:
        yield
    finally:
        _FLAT_MODELS = previous


# The model as loaded: a variation holding these values changes nothing.
_NOMINAL = dict(mass_scale=1.0, payload_kg=0.0, friction=None)


def checked_variation(variation: dict) -> dict:
    """Return a model variation with its defaults filled, rejecting unknown or invalid fields.

    `mass_scale` multiplies the mass and inertia of every robot body. `payload_kg` is then
    added at the centre of mass of `base`. `friction` is the sliding coefficient of the
    ground plane and terrain boxes; None keeps the model value.
    """
    unknown = sorted(set(variation) - set(_NOMINAL))
    if unknown:
        raise ValueError(f"Unknown model variation field: {', '.join(unknown)}")
    result = {**_NOMINAL, **variation}
    if result["friction"] is None:
        del result["friction"]
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real) for v in result.values()):
        raise ValueError("Model variation values must be numbers")
    if (not 0.5 <= result["mass_scale"] <= 2 or not 0 <= result["payload_kg"] <= 30
            or not 0 < result.get("friction", 1) <= 2):
        raise ValueError(
            "Model variation requires mass_scale in [0.5, 2], payload_kg in [0, 30] "
            "and friction in (0, 2]"
        )
    return {**_NOMINAL, **{key: float(value) for key, value in result.items()}}


class MotorSpeedLimit(RuntimeError):
    """No step was committed because a drive would leave its joint-speed limit."""


class MujocoSimulation:
    def __init__(self, xml_filename=None, terrain_config=None, variation=None, exit_length=50.):
        self.backend = "mujoco"
        # Varied mass, payload and ground friction with defaults filled; None for the model file.
        self.variation = None if variation is None else checked_variation(variation)
        varied = self.variation is not None and self.variation != _NOMINAL
        default_model = ROOT / "models/digit/digit-v3-armfixed-visiblecollision.xml"
        self.model_path = Path(xml_filename) if xml_filename else default_model
        if not self.model_path.is_absolute():
            self.model_path = ROOT / self.model_path
        self.terrain = Terrain(terrain_config)
        if _FLAT_MODELS is None or not self.terrain.flat:
            self.m = self.terrain.load_model(self.model_path, exit_length)
        else:
            key = str(self.model_path), self.model_path.stat().st_mtime_ns
            if key not in _FLAT_MODELS:
                _FLAT_MODELS[key] = self.terrain.load_model(self.model_path)
            self.m = _FLAT_MODELS[key]
            if varied:
                # A varied simulation edits its own copy; the shared model stays as compiled.
                self.m = copy.copy(self.m)
        self.d = mujoco.MjData(self.m)
        if varied:
            self._vary_model()
        self._control_indices = {}
        motors = [(i, digit_id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
                  for i, name in enumerate(robot.MOTOR_NAMES)]
        active = [(i, aid) for i, aid in motors if aid >= 0]
        self.motor_names = [robot.MOTOR_NAMES[i] for i, _ in active]
        self._motor_ids = np.array([aid for _, aid in active], dtype=int)
        joint_ids = self.m.actuator_trnid[self._motor_ids, 0]
        self._motor_dofs = self.m.jnt_dofadr[joint_ids]
        self.motor_speed_limits = robot.WALKING_SPEED_LIMITS[[i for i, _ in active]]
        self.peak_motor_speed = np.zeros(len(active))
        self.audit_contacts = False
        self.contact_audit = None
        # Joint work of the drives since `initialize`, in joules: positive and negative parts.
        self.positive_work_j = self.negative_work_j = 0.0
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._before = np.empty(mujoco.mj_stateSize(self.m, self._state_spec))
        self.termination = False
        self.default_qpos_source = (
            str(ROOT / "data/initial_states/standing.txt")
            if self.model_path.resolve() == default_model.resolve() else "model qpos0"
        )

    @property
    def init_pos(self) -> np.ndarray:
        """Load the standing seed only when the default pose is requested."""
        if self.default_qpos_source == "model qpos0":
            return self.m.qpos0.copy()
        return self._vector(self.default_qpos_source, self.m.nq)

    def _vary_model(self):
        """Apply `variation` to this simulation's model and its mass-derived constants."""
        m, v = self.m, self.variation
        # Body 0 is the world; every other body belongs to the robot.
        m.body_mass[1:] *= v["mass_scale"]
        m.body_inertia[1:] *= v["mass_scale"]
        # A point mass at the body's centre of mass leaves the inertia about that point unchanged.
        m.body_mass[m.body("base").id] += v["payload_kg"]
        if v["friction"] is not None:
            # The ground and terrain boxes have contact priority, so their coefficient governs.
            surfaces = [m.geom("ground").id, *np.flatnonzero(m.geom_group == 5)]
            if self.terrain.relief:
                surfaces.append(m.geom("exit_floor").id)
            m.geom_friction[surfaces, 0] = v["friction"]
        # Subtree masses, joint-space inertias, constraint weights and mean mass/inertia follow
        # the edited masses. The data stays at qpos0 and time zero, as created.
        mujoco.mj_setConst(m, self.d)

    @staticmethod
    def _vector(path, size):
        value = np.loadtxt(path, dtype=np.float64)
        if value.shape != (size,) or not np.isfinite(value).all():
            raise ValueError(f"Expected {size} finite values in {path}")
        return value

    def initialize(self, qpos_initial_filename="", qvel_initial_filename=""):
        q = (
            self._vector(qpos_initial_filename, self.m.nq)
            if qpos_initial_filename
            else self.init_pos
        )
        dq = (
            self._vector(qvel_initial_filename, self.m.nv)
            if qvel_initial_filename
            else np.zeros(self.m.nv)
        )
        for i in range(self.m.njnt):
            if self.m.jnt_type[i] in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
                start = self.m.jnt_qposadr[i] + (
                    3 if self.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE else 0
                )
                norm = np.linalg.norm(q[start : start + 4])
                if not np.isfinite(norm) or norm < 1e-12:
                    raise ValueError("Invalid initial joint quaternion")
                q[start : start + 4] /= norm
        self.qpos_source = (
            str(Path(qpos_initial_filename).resolve())
            if qpos_initial_filename
            else self.default_qpos_source
        )
        initial_speed = abs(dq[self._motor_dofs])
        if np.any(initial_speed > self.motor_speed_limits):
            raise ValueError("Initial actuated joint velocity exceeds the walking speed envelope")
        self.peak_motor_speed[:] = initial_speed
        self.contact_audit = ContactAudit(self.m) if self.audit_contacts else None
        self.positive_work_j = self.negative_work_j = 0.0
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q
        self.d.qvel[:] = dq
        self.termination = False
        mujoco.mj_forward(self.m, self.d)
        return self.d.qpos.copy()

    def step(self, torque=(), control_joint_names=()):
        torque = np.asarray(torque, dtype=np.float64)
        if torque.shape != (len(control_joint_names),) or not np.isfinite(torque).all():
            raise ValueError("Torques must be a finite vector matching the motor names")
        ctrl = np.zeros(self.m.nu)
        names = tuple(control_joint_names)
        indices = self._control_indices.get(names)
        if indices is None:
            indices = tuple(digit_id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in names)
            self._control_indices[names] = indices
        for value, name, aid in zip(torque, names, indices):
            if aid < 0:
                raise KeyError(f"Could not find actuator {name}")
            gear = float(self.m.actuator_gear[aid, 0])
            if not np.isfinite(gear) or gear == 0:
                raise ValueError(f"Invalid actuator gear for {name}")
            effort = value / gear
            lo, hi = self.m.actuator_ctrlrange[aid]
            if self.m.actuator_ctrllimited[aid] and not lo - 1e-10 <= effort <= hi + 1e-10:
                raise ValueError(f"Torque exceeds model limits for {name}: {value}")
            ctrl[aid] = effort
        mujoco.mj_getState(self.m, self.d, self._before, self._state_spec)
        previous_speed = self.d.qvel[self._motor_dofs].copy()
        speed = self._integrate(ctrl)
        if np.any(abs(speed) > self.motor_speed_limits):
            i = int(np.argmax(abs(speed) / self.motor_speed_limits))
            mujoco.mj_setState(self.m, self.d, self._before, self._state_spec)
            mujoco.mj_forward(self.m, self.d)
            mujoco.mj_setState(self.m, self.d, self._before, self._state_spec)
            self.termination = True
            raise MotorSpeedLimit(
                f"{self.motor_names[i]} attempted {speed[i]:.6f} rad/s, "
                f"limit {self.motor_speed_limits[i]:.6f} rad/s"
            )
        np.maximum(self.peak_motor_speed, abs(speed), out=self.peak_motor_speed)
        if self.contact_audit is not None:
            self.contact_audit.record(self.d)
        # Each drive's torque times its mean joint speed over the tick; drives do not share work.
        work = (self.d.qfrc_actuator[self._motor_dofs] * 0.5 * (previous_speed + speed)
                * self.m.opt.timestep)
        self.positive_work_j += float(work[work > 0].sum())
        self.negative_work_j -= float(work[work < 0].sum())
        self.termination = False
        return self.termination

    def motor_torques(self):
        """Applied actuator joint torques in motor_names order, in Nm."""
        return self.d.qfrc_actuator[self._motor_dofs]

    def motor_speed(self):
        """Return the joint-output speeds of `motor_names`, in rad/s."""
        return self.d.qvel[self._motor_dofs]

    def step_passive(self):
        """Advance one tick with every drive unpowered; the drive speed rule covers powered ticks."""
        self._integrate(np.zeros(self.m.nu))

    def _integrate(self, ctrl):
        self.d.ctrl[:] = ctrl
        warnings = self.d.warning.number.copy()
        mujoco.mj_step(self.m, self.d)
        if np.any(self.d.warning.number > warnings):
            self.termination = True
            raise RuntimeError("MuJoCo emitted a new simulation warning")
        if not np.isfinite(self.d.qvel).all() or not np.isfinite(self.d.qpos).all():
            self.termination = True
            raise FloatingPointError("Non-finite MuJoCo state")
        return self.d.qvel[self._motor_dofs]

    def step_perfecttracking(self, trajectory, traj_joint_names):
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if trajectory.shape != (len(traj_joint_names),) or not np.isfinite(trajectory).all():
            raise ValueError("Invalid position trajectory")
        for value, name in zip(trajectory, traj_joint_names):
            jid = digit_id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0 or self.m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise KeyError(f"Expected a hinge joint: {name}")
            self.d.qpos[self.m.jnt_qposadr[jid]] = value
            self.d.qvel[self.m.jnt_dofadr[jid]] = 0
        self.d.ctrl[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.d.time += self.m.opt.timestep
