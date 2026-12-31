"""Real-model state conversion, live model limits and model lifetime contracts."""

import gc
import weakref

import mujoco
import numpy as np
import pytest

from src import robot
from src.paths import ROOT
from src.reference.alip import alip
from src.simulation.contacts import ContactAudit, ExitPlane, FootContactLoads
from src.simulation.mapping import digit_id, digit_sole_pose
from src.simulation.mujoco import MotorSpeedLimit, MujocoSimulation


@pytest.mark.parametrize("model", ["digit-v3-armfixed-visiblecollision.xml", "digit-v3.xml"])
def test_observation_reads_current_arrays_and_preserves_native_views(model):
    physics = MujocoSimulation(ROOT / "models/digit" / model)
    physics.initialize(ROOT / "data/initial_states/standing.txt")
    m, d = physics.m, physics.d
    observation = alip.Observation()
    retained = observation.motor.position
    rng = np.random.default_rng(127)
    joints = [digit_id(m, mujoco.mjtObj.mjOBJ_JOINT, name) for name in robot.MOTOR_NAMES]
    passive = [digit_id(m, mujoco.mjtObj.mjOBJ_JOINT, name) for name in robot.JOINT_NAMES]
    actuators = [digit_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in robot.MOTOR_NAMES]
    for _ in range(5):
        # Conversion diagnostics deliberately assign state; these are not locomotion rollouts.
        d.qpos[:] = rng.normal(size=m.nq)
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        d.qvel[:] = rng.normal(size=m.nv)
        d.actuator_force[:] = rng.normal(size=m.nu)
        m.actuator_gear[:, 0] *= 1.01
        d.time += 0.5
        observation.imu.magnetic_field[:] = 9
        assert robot.read_mujoco(m, d, observation) is observation
        np.testing.assert_array_equal(retained, d.qpos[m.jnt_qposadr[joints]])
        np.testing.assert_array_equal(observation.motor.velocity, d.qvel[m.jnt_dofadr[joints]])
        np.testing.assert_array_equal(observation.joint.position, d.qpos[m.jnt_qposadr[passive]])
        np.testing.assert_array_equal(observation.joint.velocity, d.qvel[m.jnt_dofadr[passive]])
        expected = [d.actuator_force[a] * m.actuator_gear[a, 0] if a >= 0 else 0 for a in actuators]
        np.testing.assert_array_equal(observation.motor.torque, expected)
        rotation, velocity = np.empty(9), np.empty(3)
        mujoco.mju_quat2Mat(rotation, d.qpos[3:7])
        mujoco.mju_mulMatTVec(velocity, rotation.reshape(3, 3), d.qvel[:3])
        np.testing.assert_array_equal(observation.base.translation, d.qpos[:3])
        np.testing.assert_array_equal(observation.base.linear_velocity, velocity)
        np.testing.assert_array_equal(observation.base.angular_velocity, d.qvel[3:6])
        np.testing.assert_array_equal(observation.imu.magnetic_field, np.zeros(3))
        assert observation.time == d.time


def test_warmed_mapping_keeps_torque_checks_transactional_and_fixed_joint_checks_live():
    physics = MujocoSimulation()
    physics.initialize()
    m, d = physics.m, physics.d
    name = "left-knee"
    aid = digit_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    physics.step([0.0], [name])
    observation = robot.read_mujoco(m, d, alip.Observation())
    for gear in (2.0, -2.0):
        m.actuator_gear[aid, 0] = gear
        physics.step([0.1], [name])
        assert d.ctrl[aid] == 0.1 / gear
    # Duplicate names retain the existing last-write semantics after name resolution is warm.
    physics.step([0.1, 0.2], [name, name])
    assert d.ctrl[aid] == -0.1
    before, time = d.ctrl.copy(), d.time
    m.actuator_ctrlrange[aid] = [-0.01, 0.01]
    with pytest.raises(ValueError, match="exceeds model limits"):
        physics.step([0.1], [name])
    np.testing.assert_array_equal(d.ctrl, before)
    assert d.time == time
    m.actuator_gear[aid, 0] = 0
    with pytest.raises(ValueError, match="Invalid actuator gear"):
        physics.step([0.0], [name])
    np.testing.assert_array_equal(d.ctrl, before)
    assert d.time == time
    jid = digit_id(m, mujoco.mjtObj.mjOBJ_JOINT, "left-elbow")
    m.jnt_range[jid] = [-0.1, 0.1]
    with pytest.raises(KeyError, match="Missing actuator for a non-fixed motor"):
        robot.read_mujoco(m, d, observation)


def test_model_name_resolution_does_not_retain_discarded_models():
    physics = MujocoSimulation()
    physics.initialize()
    robot.read_mujoco(physics.m, physics.d, alip.Observation())
    digit_sole_pose(physics.m, physics.d, "left")
    model_ref = weakref.ref(physics.m)
    del physics
    gc.collect()
    assert model_ref() is None
    # A separate model with different names/actuation must resolve independently.
    physics = MujocoSimulation(ROOT / "models/digit/digit-v3.xml")
    physics.initialize(ROOT / "data/initial_states/standing.txt")
    assert digit_id(physics.m, mujoco.mjtObj.mjOBJ_ACTUATOR, "left-elbow") >= 0
    rotation, position = digit_sole_pose(physics.m, physics.d, "left")
    assert rotation.shape == (3, 3) and position.shape == (3,)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-15)


def test_new_mujoco_warning_is_detected_after_step():
    physics = MujocoSimulation()
    physics.initialize()
    physics.step()
    # An intentional invalid-velocity diagnostic exercises the real simulator warning boundary.
    physics.d.qvel[0] = 1e20
    with pytest.raises(RuntimeError, match="MuJoCo emitted a new simulation warning"):
        physics.step()
    assert physics.termination
    assert physics.d.warning.number.sum() > 0
    physics.initialize()
    assert not physics.d.warning.number.any()
    assert not physics.step()


@pytest.mark.parametrize("direction", [-1, 1])
def test_speed_envelope_rejects_backdriven_knee_without_advancing(direction):
    physics = MujocoSimulation()
    physics.audit_contacts = True
    physics.initialize()
    m, d = physics.m, physics.d
    joint = digit_id(m, mujoco.mjtObj.mjOBJ_JOINT, "left-knee")
    dof = m.jnt_dofadr[joint]
    d.qvel[dof] = direction * 8.49
    d.qfrc_applied[dof] = direction * 1e4
    mujoco.mj_forward(m, d)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(m, state_type))
    mujoco.mj_getState(m, d, before, state_type)
    with pytest.raises(MotorSpeedLimit, match="left-knee.*8.508500"):
        physics.step([0.], ["left-knee"])
    after = np.empty_like(before)
    mujoco.mj_getState(m, d, after, state_type)
    np.testing.assert_array_equal(after, before)
    assert physics.contact_audit.ticks == 0


def test_contact_audit_separates_support_timing_and_zero_load():
    """Check a terminal overlap, a solved tick and an inactive geometric contact."""
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="left-toe-roll" pos="0 0 .099">
            <freejoint/><geom size=".1" gap=".005" margin=".005"/>
          </body>
          <body name="right-toe-roll" pos=".3 0 .099">
            <freejoint/><geom size=".1"/>
          </body>
          <body name="knee" pos="1 0 1"><freejoint/><geom size=".1"/></body>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    audit = ContactAudit(model)
    mujoco.mj_step(model, data)
    audit.record(data)
    assert audit.report(data, 0, 1)["collision_free"]
    data.qpos[7] = .19
    before = data.qpos.copy()
    terminal = audit.report(data, 0, 1)
    assert not terminal["collision_free"] and not terminal["events"]
    assert terminal["terminal"][0]["normal_n"] is None
    np.testing.assert_array_equal(before, data.qpos)
    mujoco.mj_step(model, data)
    audit.record(data)
    data.qpos[7] = .202
    data.qpos[16] = .09
    mujoco.mj_step(model, data)
    audit.record(data)
    report = audit.report(data, 1, 2)
    first, second = report["events"]
    assert first["tick"] == 1 and first["pairs"][0]["normal_n"] > 0
    assert first["pairs"][0]["bodies"] == ["left-toe-roll", "right-toe-roll"]
    assert {p["kind"] for p in second["pairs"]} == {"self", "ground"}
    assert next(p["normal_n"] for p in second["pairs"] if p["kind"] == "self") == 0
    with pytest.raises(ValueError, match="coverage"):
        audit.report(data, 1, 3)


def test_speed_envelope_brakes_commanded_drive_and_simulator_records_peak():
    from src.control.speed_envelope import SpeedEnvelope

    physics = MujocoSimulation()
    physics.initialize()
    envelope = SpeedEnvelope(physics)
    m, d = physics.m, physics.d
    name = "left-knee"
    index = physics.motor_names.index(name)
    dof = m.jnt_dofadr[digit_id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]
    limit, cap = envelope.speed_limits[index], envelope.torque_limits[index]
    np.testing.assert_array_equal(envelope.apply([7.], [name], physics.motor_speed()), [7.])
    assert envelope.braking_steps == 0
    for sign in (-1, 1):
        d.qvel[dof] = sign * 0.95 * limit
        applied = envelope.apply([sign * 10.], [name], physics.motor_speed())
        np.testing.assert_allclose(applied, [sign * (10. - 0.5 * (cap + 10.))])
        d.qvel[dof] = sign * 1.2 * limit
        np.testing.assert_allclose(envelope.apply([0.], [name], physics.motor_speed()),
                                   [-sign * cap])
    assert envelope.braking_steps == 4
    d.qvel[dof] = 8.4
    physics.step(envelope.apply([0.], [name], physics.motor_speed()), [name])
    assert d.time == m.opt.timestep
    assert abs(d.qvel[dof]) <= 8.5085
    assert physics.peak_motor_speed[index] == abs(d.qvel[dof])
    envelope.reset()
    physics.initialize()
    assert not physics.peak_motor_speed.any() and envelope.braking_steps == 0


def test_missing_standing_seed_only_blocks_default_reset(tmp_path, monkeypatch):
    """Explicit poses and custom models do not require the default standing seed."""
    (tmp_path / "models").symlink_to(ROOT / "models")
    seeds = tmp_path / "data/initial_states"
    seeds.mkdir(parents=True)
    (seeds / "comment_pose.txt").symlink_to(ROOT / "data/initial_states/comment_pose.txt")
    monkeypatch.setattr("src.simulation.mujoco.ROOT", tmp_path)
    physics = MujocoSimulation()
    with pytest.raises(FileNotFoundError, match="standing.txt"):
        physics.initialize()
    physics.initialize(ROOT / "data/initial_states/standing.txt")
    custom = MujocoSimulation(ROOT / "models/digit/digit-v3.xml")
    np.testing.assert_array_equal(custom.init_pos, custom.m.qpos0)

@pytest.mark.parametrize("model", ["digit-v3-armfixed-visiblecollision.xml", "digit-v3.xml"])
def test_contact_readers_resolve_both_feet(model):
    """Resolve both naming conventions without treating a missing body as index -1."""
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models/digit" / model))
    toes = ExitPlane(m, 1.).toes
    loads = FootContactLoads(m)
    assert set(toes) <= ContactAudit(m).feet
    assert loads.side_by_body[toes].tolist() == [0, 1]
    assert loads.side_by_body[-1] == -1
