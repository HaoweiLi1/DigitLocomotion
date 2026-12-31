"""Real extension, simulator, controller and learning functional contracts."""

from src.paths import ROOT
from pathlib import Path
import gc
import json
import numpy as np
import pytest
import mujoco
from src.reference.alip import AlipReference, alip
from src import robot as utils
from src.simulation.mujoco import MujocoSimulation


@pytest.fixture
def physics():
    p = MujocoSimulation()
    p.initialize()
    return p


def test_extension_provenance_and_model(physics):
    assert Path(alip.__file__).resolve().parent == ROOT / "src/native"
    assert (physics.m.nq, physics.m.nv, physics.m.nu, physics.m.neq) == (61, 54, 12, 6)
    assert utils.NUM_MOTORS == 20 and utils.NUM_JOINTS == 10


@pytest.mark.parametrize(
    "group,name,size",
    [
        (g, n, k)
        for g, names, k in [
            ("base", ["translation", "linear_velocity", "angular_velocity"], 3),
            ("imu", ["linear_acceleration", "magnetic_field", "angular_velocity"], 3),
            ("motor", ["position", "velocity", "torque"], 20),
            ("joint", ["position", "velocity"], 10),
        ]
        for n in names
    ],
)
def test_observation_owner_and_setter(group, name, size):
    parent = alip.Observation()
    owner = getattr(parent, group)
    setattr(owner, name, np.arange(size, dtype=np.float64))
    a = getattr(owner, name)
    a[-1] = 73
    assert getattr(owner, name)[-1] == 73
    for bad in (
        np.zeros(size - 1),
        np.zeros((1, size)),
        np.zeros(size * 2)[::2],
        np.zeros(size, dtype=np.float32),
    ):
        before = a.copy()
        with pytest.raises((ValueError, TypeError)):
            setattr(owner, name, bad)
        np.testing.assert_array_equal(a, before)
    del parent, owner
    gc.collect()
    _owners = [alip.Observation() for _ in range(100)]
    a[-1] = 91
    assert a[-1] == 91 and a.base is not None


@pytest.mark.parametrize("name", ["torque_limit", "velocity_limit", "damping_limit"])
def test_limits_owner_and_setter(name):
    parent = alip.Limits()
    setattr(parent, name, list(range(20)))
    a = getattr(parent, name)
    assert a.shape == (20,)
    for bad in (np.ones(19), np.ones(40)[::2], np.ones((2, 10)), np.ones(20, dtype=np.int32)):
        with pytest.raises((ValueError, TypeError)):
            setattr(parent, name, bad)
    del parent
    gc.collect()
    a[0] = 9
    assert a[0] == 9


def test_packed_command_owner_and_setter():
    cmd = alip.Command()
    a = cmd.motors
    a["torque"][:] = np.arange(20)
    assert cmd.motors["torque"][19] == 19
    with pytest.raises(ValueError):
        cmd.motors = np.zeros(19, dtype=alip.llapi_motor_dtype)
    with pytest.raises(ValueError):
        cmd.motors = np.zeros(40, dtype=alip.llapi_motor_dtype)[::2]
    del cmd
    gc.collect()
    assert np.sum(a["torque"]) == 190
    a["damping"][:] = 1


@pytest.mark.parametrize("slot", [0, 1, 2])
@pytest.mark.parametrize("kind", ["float32", "int32", "list", "stride", "readonly", "2d", "short"])
def test_update_rejects_invalid_outputs_before_write(physics, slot, kind):
    r = AlipReference(init_ctrl_mode=0)
    r.initialize()
    obs = utils.read_mujoco(physics.m, physics.d, r.observation)
    arrays = [np.full(20, 31.0), np.full(20, 37.0), np.full(1, 41.0)]
    n = arrays[slot].size
    if kind in ("float32", "int32"):
        bad = np.full(n, 99, dtype=kind)
    elif kind == "list":
        bad = [99.0] * n
    elif kind == "stride":
        bad = np.full(2 * n, 99.0)[::2]
    elif kind == "readonly":
        bad = np.full(n, 99.0)
        bad.flags.writeable = False
    elif kind == "2d":
        bad = np.full((1, n), 99.0)
    else:
        bad = np.full(n + 1, 99.0)
    arrays[slot] = bad
    before = [np.array(a, copy=True) for a in arrays]
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        r.controller.update(r.command, *arrays, np.zeros(2), obs, r.limits)
    for a, b in zip(arrays, before):
        np.testing.assert_array_equal(a, b)


def test_update_writeback_and_history_reset(physics):
    r = AlipReference(init_ctrl_mode=0)
    r.initialize()
    result = r.update(physics)
    assert len(result) == 7 and np.isfinite(result[0].motors["torque"]).all()
    assert result[4] is r.target_position
    r.target_position[0] = 9
    assert r.target_history[0][0] == 0
    r.initialize()
    assert not r.target_history


def test_observation_all_joints_and_fixed_arm_actuators(physics):
    m, d = physics.m, physics.d
    for i, name in enumerate(utils.MOTOR_NAMES):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[m.jnt_qposadr[jid]] = 0.01 * i
        d.qvel[m.jnt_dofadr[jid]] = 0.02 * i
    for i, name in enumerate(utils.JOINT_NAMES):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[m.jnt_qposadr[jid]] = 0.03 * i
        d.qvel[m.jnt_dofadr[jid]] = 0.04 * i
    d.actuator_force[:] = np.arange(m.nu) + 1
    o = utils.read_mujoco(m, d, alip.Observation())
    np.testing.assert_allclose(o.motor.position, np.arange(20) * 0.01)
    np.testing.assert_allclose(o.motor.velocity, np.arange(20) * 0.02)
    np.testing.assert_allclose(o.joint.position, np.arange(10) * 0.03)
    np.testing.assert_allclose(o.joint.velocity, np.arange(10) * 0.04)
    np.testing.assert_allclose(o.motor.torque[12:], 0)
    np.testing.assert_allclose(o.motor.torque[:12], d.actuator_force * m.actuator_gear[:, 0])


def test_reset_and_transactional_torque_and_perfect_tracking(physics):
    p = physics
    start = p.d.qpos.copy()
    p.step()
    assert p.d.time > 0
    p.initialize()
    assert p.d.time == 0
    np.testing.assert_allclose(p.d.qpos, start)
    before = p.d.ctrl.copy()
    time = p.d.time
    with pytest.raises(ValueError):
        p.step([1e6], ["left-knee"])
    np.testing.assert_array_equal(p.d.ctrl, before)
    assert p.d.time == time
    p.d.qvel[:] = 1
    p.step_perfecttracking([0.1], ["left-knee"])
    jid = mujoco.mj_name2id(p.m, mujoco.mjtObj.mjOBJ_JOINT, "left-knee")
    assert p.d.qpos[p.m.jnt_qposadr[jid]] == 0.1 and p.d.qvel[p.m.jnt_dofadr[jid]] == 0
    assert p.m.actuator_ctrllimited.all()


@pytest.mark.parametrize("side,toes", [(-1, [4, 5]), (1, [10, 11]), (0, [])])
def test_outer_pd_toes_and_bounded_policy(side, toes):
    from src.control.pd import FeedforwardPD

    c = FeedforwardPD(limit_torque=True)
    torque, names = c.update(
        np.zeros(20), np.ones(20) * 0.01, np.ones(20) * 0.1, np.zeros(20), side
    )
    assert names == utils.MOTOR_NAMES[:12]
    for j in toes:
        assert torque[j] == 0
    assert np.all(np.abs(torque) <= np.array(utils.TORQUE_LIMITS[:12]) + 1e-10)


def fourier():
    from src.reference.fourier import FourierReference

    data = json.loads((ROOT / "configs/fourier.json").read_text())
    r = FourierReference()
    r.initialize(
        *[
            np.asarray(data[k])
            for k in ("fourier_coefficients", "initial_target_position", "initial_target_velocity")
        ],
        False,
    )
    return r


def test_fourier_derivatives_phase_history_and_closure(physics):
    r = fourier()
    p = physics
    for t in (0, 0.07, 0.2, 0.3999):
        F, dF, ddF = r.fourier_kernel(t, 12.0, r.degree)
        h = 1e-6
        Fp, dFp, _ = r.fourier_kernel(t + h, 12.0, r.degree)
        Fm, dFm, _ = r.fourier_kernel(t - h, 12.0, r.degree)
        np.testing.assert_allclose((Fp - Fm) / (2 * h), dF, atol=1e-9)
        np.testing.assert_allclose((dFp - dFm) / (2 * h), ddF, atol=1e-8)
    p.d.time = 0.4
    result = r.update(p.m, p.d)
    assert result[5][0] == 1
    np.testing.assert_allclose(result[4][:6], -r.initial_target_velocity[6:12], atol=1e-10)
    first = r.target_history[-1].copy()
    p.d.time = 0.401
    r.update(p.m, p.d)
    np.testing.assert_array_equal(r.target_history[-2], first)
    r.update(p.m, p.d)
    assert len(r.target_history) == 2
    p.d.time = 1.2
    r.update(p.m, p.d)
    assert r.stance_leg_output[0] == 1
    assert r.closure.last_residual < 1e-8


def test_fourier_closure_is_solved_about_the_stance_sole(physics):
    """Beyond 128 m one ulp of world position exceeds the solver's residual tolerance."""
    p = physics
    near = fourier().update(p.m, p.d)[7].copy()
    p.d.qpos[0] += 200.0
    mujoco.mj_forward(p.m, p.d)
    r = fourier()
    solver, positions = r.closure, []

    class Recorder:
        def solve(self, q_out, stance, rotation, position, q_in):
            positions.append(position.copy())
            solver.solve(q_out, stance, rotation, position, q_in)

    r.closure = Recorder()
    far = r.update(p.m, p.d)[7]
    np.testing.assert_array_equal(positions, [np.zeros(3)])
    np.testing.assert_allclose(far - near, [200.0, 0, 0, 0, 0, 0], atol=1e-9)


def test_fourier_output_buffers_and_failure_do_not_write(physics):
    r = fourier()
    r.update(physics.m, physics.d)
    solver = r.closure
    q = np.zeros(36)
    q[[6, 7, 8, 11, 13, 16, 21, 22, 23, 26, 28, 31]] = r.target_position[:12]
    output = np.full(36, 73.0)
    rotation = np.eye(3).reshape(9)
    position = np.zeros(3)
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        solver.solve(output, np.array([0.0]), rotation, position, q)
    assert np.all(output == 73)
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        solver.solve(output.astype(np.float32), np.array([-1.0]), rotation, position, q)
    q[0] = np.nan
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        solver.solve(output, np.array([-1.0]), rotation, position, q)
    assert np.all(output == 73)


def test_pybullet_digit_mapping_and_multiple_clients():
    import pybullet as pb
    from src.simulation.bullet import BulletSimulation

    first = BulletSimulation(gui=False)
    second = None
    try:
        second = BulletSimulation(gui=False)
        for i, name in enumerate(utils.JOINT_NAMES):
            jid = first.jointNameToId[name]
            pb.resetJointState(
                first.robot_id, jid, 0.01 * i, 0.02 * i, physicsClientId=first.server_id
            )
        obs = utils.read_bullet(first, alip.Observation())
        for i, name in enumerate(utils.JOINT_NAMES):
            expected = pb.getJointState(
                first.robot_id, first.jointNameToId[name], physicsClientId=first.server_id
            )
            np.testing.assert_allclose([obs.joint.position[i], obs.joint.velocity[i]], expected[:2])
        first.step()
        assert first.simulation_time > 0 and second.simulation_time == 0
        assert pb.getNumConstraints(physicsClientId=first.server_id) == 6
    finally:
        first.disconnect()
        if second:
            second.disconnect()


def test_rl_reset_reward_step_and_real_gradient_checkpoint(tmp_path):
    import torch
    from src.learning.env import LocomotionEnv
    from src.learning.ddpg import DDPGAgent

    torch.set_num_threads(1)
    torch.manual_seed(7)
    np.random.seed(7)
    env = LocomotionEnv(max_steps=40)
    state = env.reset()
    assert state.shape == (60,) and not env.termination
    agent = DDPGAgent(
        0.001, 0.001, 0.995, 60, [32, 16], 4, 8, 0.01, "cpu", action_limit=env.action_limit
    )
    before = [p.detach().clone() for p in agent.actor.parameters()]
    for i in range(24):
        action = agent.choose_action(state, 0, False)
        assert np.all(abs(action) <= 0.05)
        ns, reward, done = env.step(action)
        agent.remember(state, action, reward, ns, done)
        loss = agent.learn()
        state = ns
        if done:
            state = env.reset()
    assert agent.learn_steps > 0 and np.isfinite(list(loss.values())).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))
    path = tmp_path / "trained.pt"
    agent.save_checkpoint(path)
    restored = DDPGAgent(
        0.001, 0.001, 0.995, 60, [32, 16], 4, 8, 0.01, "cpu", action_limit=env.action_limit
    )
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(
        agent.choose_action(state, 0, True), restored.choose_action(state, 0, True)
    )
    assert restored.learn_steps == agent.learn_steps
    env.termination = True
    state = env.reset()
    assert env.physics.d.time == 0 and env.steps == 0 and not env.termination
    with pytest.raises(ValueError):
        env.step(np.ones(5))
    env.physics.d.qpos[2] = 0.2
    assert env._reason() == "fall"
    env.reset()
    env.physics.d.qpos[0] = env.initial_xyz[0] + 0.31
    assert env._reason() == "goal_reached"


def test_rl_float32_action_boundary_is_returned_exactly_in_range():
    import torch
    from src.learning.ddpg import DDPGAgent

    agent = DDPGAgent(0.001, 0.001, 0.99, 4, [32, 16], 4, 8, 0.01, "cpu")
    with torch.no_grad():
        agent.actor.mu.bias.fill_(100.0)
    action = agent.choose_action(np.zeros(4), 0, True)
    assert action.dtype == np.float64 and np.all(action <= 0.05) and np.all(action >= -0.05)


def test_pybullet_velocity_file(tmp_path):
    import pybullet as pb
    from src.simulation.bullet import BulletSimulation

    p = BulletSimulation(gui=False)
    count = sum(
        pb.getJointInfo(p.robot_id, i, physicsClientId=p.server_id)[2] != pb.JOINT_FIXED
        for i in range(p.num_joints)
    )
    p.disconnect()
    v = np.linspace(0.01, 0.02, 6 + count)
    path = tmp_path / "velocity.txt"
    np.savetxt(path, v)
    p = BulletSimulation(gui=False, qvel_initial_filename=str(path))
    try:
        linear, angular = pb.getBaseVelocity(p.robot_id, physicsClientId=p.server_id)
        np.testing.assert_allclose(np.r_[linear, angular], v[:6])
        moving = [
            i
            for i in range(p.num_joints)
            if pb.getJointInfo(p.robot_id, i, physicsClientId=p.server_id)[2] != pb.JOINT_FIXED
        ]
        np.testing.assert_allclose(
            [pb.getJointState(p.robot_id, i, physicsClientId=p.server_id)[1] for i in moving], v[6:]
        )
    finally:
        p.disconnect()


def test_score_plots(tmp_path):
    from src.learning.plots import plot_score

    path = tmp_path / "scores.txt"
    np.savetxt(path, [-10, -8, -7, -4, -2])
    averages = plot_score("Functional training", path, tmp_path / "scores.png")
    np.testing.assert_allclose(averages, [-10, -9, -25 / 3, -29 / 4, -31 / 5])
    assert (tmp_path / "scores.png").stat().st_size > 1000


@pytest.mark.parametrize(
    "vel",
    [np.zeros(3), np.zeros((1, 2)), np.zeros(4)[::2], np.array([np.nan, 0]), np.array([0, np.inf])],
)
def test_desired_velocity_invalid_inputs(physics, vel):
    r = AlipReference(init_ctrl_mode=0)
    r.initialize()
    obs = utils.read_mujoco(physics.m, physics.d, r.observation)
    q = np.full(20, 31.0)
    dq = np.full(20, 37.0)
    stance = np.array([41.0])
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        r.controller.update(r.command, q, dq, stance, vel, obs, r.limits)
    assert np.all(q == 31) and np.all(dq == 37) and stance[0] == 41


def test_standing_height_parameter(physics):
    r = AlipReference(init_ctrl_mode=1)
    r.initialize()
    r.controller.standing_height = 0.98
    assert r.controller.standing_height == 0.98
    result = r.update(physics)
    assert np.isfinite(result[0].motors["torque"]).all()


def test_fully_actuated_digit_mapping_and_model_limits():
    p = MujocoSimulation(ROOT / "models/digit/digit-v3.xml")
    p.initialize(ROOT / "data/initial_states/standing.txt")
    assert (p.m.nq, p.m.nv, p.m.nu) == (61, 54, 20)
    for i, name in enumerate(utils.MOTOR_NAMES):
        jid = utils.digit_id(p.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        aid = utils.digit_id(p.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        assert jid >= 0 and aid >= 0
        p.d.qvel[p.m.jnt_dofadr[jid]] = 0.01 * i
        p.d.actuator_force[aid] = i + 1
    o = utils.read_mujoco(p.m, p.d, alip.Observation())
    for i, name in enumerate(utils.MOTOR_NAMES):
        aid = utils.digit_id(p.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        np.testing.assert_allclose(o.motor.torque[i], (i + 1) * p.m.actuator_gear[aid, 0])
    np.testing.assert_allclose(o.motor.velocity, np.arange(20) * 0.01)
    for name in utils.JOINT_NAMES:
        assert utils.digit_id(p.m, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    limits = utils.model_torque_limits(p.m, utils.MOTOR_NAMES, utils.TORQUE_LIMITS)
    assert limits[0] == 113.0 and limits[12] == 113.0
    assert utils.digit_id(p.m, mujoco.mjtObj.mjOBJ_JOINT, "left-does-not-exist") == -1
    p.initialize(ROOT / "data/initial_states/standing.txt")
    r = AlipReference(init_ctrl_mode=1)
    r.initialize()
    r.controller.enable_effective_torque_limits = True
    for _ in range(100):
        command, _, _, dq, _, _, _ = r.update(p)
        effort = command.motors["torque"] + command.motors["damping"] * (
            command.motors["velocity"] - dq
        )
        assert np.all(abs(effort) <= limits + 1e-10)
        p.step(effort, utils.MOTOR_NAMES)
    assert abs(p.d.time - 0.05) < 1e-10
    assert not any(w.number for w in p.d.warning)
