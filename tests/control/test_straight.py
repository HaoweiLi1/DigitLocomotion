"""Straight-line feedback controllers and the original baselines."""


import mujoco
import numpy as np
import pytest

from src import robot
from src.commands.simulate import simulate
from src.control.straight import StraightLineFeedback
from src.learning.baselines import OriginalControllerEnv, original_controller_settings
from src.learning.rollout import run_episode
from src.native import _alip
from src.paths import feedback_config, ROOT
from src.reference.alip import AlipReference, ControlInfeasible
from src.reference.balance import FourierBalance
from src.simulation.mujoco import MujocoSimulation


def test_straight_feedback_samples_velocity_and_resets_integral():
    config = feedback_config("straight_alip")
    feedback = StraightLineFeedback(config)
    q = np.array([0., 0., 1., 1., 0., 0., 0.])
    v = np.zeros(6)
    command, yaw = feedback.update(0., q, v, [1., 0.])
    np.testing.assert_array_equal(command, [0., 0.])
    assert yaw == 0
    q[0] = .02
    feedback.update(.02, q, v, [1., 0.])
    assert feedback.velocity[0] == pytest.approx(-np.expm1(-.02 / .6))
    # Two seconds of stationary motion yields a positive, bounded PI correction.
    for step in range(2, 151):
        command, _ = feedback.update(step * .02, q, v, [1., 0.])
    assert 1.0 < command[0] <= 1.8
    assert feedback.integral >= 0
    feedback.reset()
    np.testing.assert_array_equal(feedback.update(0., q, v, [1., 0.])[0], [0., 0.])
    assert feedback.integral == 0
    with pytest.raises(ValueError, match="zero vy"):
        feedback.update(.02, q, v, [1., .1])


def test_straight_feedback_world_heading_and_lateral_signs():
    config = feedback_config("straight_alip")
    feedback = StraightLineFeedback(config)
    q = np.array([0., 0., 1., 1., 0., 0., 0.])
    v = np.zeros(6)
    feedback.update(0., q, v, [1., 0.])
    q[1] = .1
    q[3:7] = [np.cos(.05), 0., 0., np.sin(.05)]
    v[5] = .2
    before = q.copy()
    command, yaw = feedback.update(.0005, q, v, [1., 0.])
    assert command[1] == pytest.approx(-.06)
    assert yaw == pytest.approx(.04)
    np.testing.assert_array_equal(q, before)


def test_native_heading_target_changes_effort_before_saturation():
    p = MujocoSimulation()
    p.initialize()
    original, corrected = AlipReference(), AlipReference()
    for reference in (original, corrected):
        reference.initialize()
    corrected.controller.heading_correction = .02
    a, _, _, _, qa, _, stance = original.update(p, [0., 0.])
    b, _, _, _, qb, _, _ = corrected.update(p, [0., 0.])
    sign = stance[0]
    np.testing.assert_allclose((qb - qa)[[1, 7]], [sign * .02, -sign * .02])
    effort_delta = np.array(b.motors, copy=True)["torque"] - np.array(a.motors, copy=True)["torque"]
    expected = np.zeros(20)
    expected[[1, 7]] = [sign * 16., -sign * 16.]
    np.testing.assert_allclose(effort_delta, expected, atol=1e-10)
    with pytest.raises(ValueError, match="finite"):
        corrected.controller.heading_correction = np.nan


@pytest.mark.parametrize("stance", [-1, 1])
def test_fourier_cartesian_height_velocity_and_joint_bounds(stance):
    p = MujocoSimulation()
    p.initialize()
    balance = FourierBalance(cartesian=True)
    obs = robot.read_mujoco(p.m, p.d, _alip.Observation())
    qd, dqd = np.array(obs.motor.position), np.zeros(20)
    phase, period = .25, .3
    balance.apply(p.m, p.d, qd, dqd, stance, phase, period, [0., 0.])
    roll, pitch, yaw = robot.quaternion_to_euler(*p.d.qpos[3:7])
    q = np.r_[p.d.qpos[:3], yaw, pitch, roll, p.d.qpos[balance.qadr]]
    solved = q.copy()
    st, sw = (6, 18) if stance == -1 else (18, 6)
    offset = 6 if stance == -1 else 0
    indices = [sw, sw + 2, sw + 3, st + 3]
    motors = [offset, offset + 2, offset + 3, 3 if stance == -1 else 9]
    solved[indices] = qd[motors]
    solved[[10, 22]] = 0
    solved[[11, 23]] = -solved[[9, 21]]
    solved[st + 2] = q[st + 2] + .5 * (solved[st + 3] - q[st + 3])
    y, jacobian = _alip.walking_kinematics(solved, balance.heading, stance)
    blend = .5 * (1 - np.cos(np.pi * phase))
    expected_height = (1 - blend) * balance.start[2] + .1 * np.sin(np.pi * phase)
    np.testing.assert_allclose(y[2:], [expected_height, .95], atol=1e-5)
    rates = np.zeros(30)
    rates[indices] = dqd[motors]
    rates[[11, 23]] = -rates[[9, 21]]
    rates[st + 2] = .5 * rates[st + 3]
    expected_rate = (-.5 * np.pi / period * np.sin(np.pi * phase) * balance.start[2]
                     + .1 * np.pi / period * np.cos(np.pi * phase))
    np.testing.assert_allclose((jacobian @ rates)[2:], [expected_rate, 0.], atol=1e-8)
    bounds = balance.joint_bounds[np.asarray(indices) - 6]
    assert np.all(solved[indices] >= bounds[:, 0])
    assert np.all(solved[indices] <= bounds[:, 1])


def test_fourier_failed_state_reports_active_limit_without_changing_motor_targets():
    """Replay an IK input, not a walking episode: test seed 130007, episode 2 at 1.4305 s."""
    p = MujocoSimulation()
    p.initialize()
    balance = FourierBalance(cartesian=True)
    obs = robot.read_mujoco(p.m, p.d, _alip.Observation())
    balance.apply(p.m, p.d, np.array(obs.motor.position), np.zeros(20), -1, .25, .3, [0., 0.])
    with np.load(ROOT / "tests/data/fourier-ik-limit.npz") as saved:
        p.d.qpos[:] = saved["qpos"]
        p.d.qvel[:] = saved["qvel"]
        p.d.time = float(saved["time"])
        mujoco.mj_forward(p.m, p.d)
        balance.stance = int(saved["stance"])
        balance.heading = float(saved["heading"])
        balance.rotation = saved["rotation"].copy()
        balance.start = saved["start"].copy()
        qd, dqd = saved["qd"].copy(), saved["dqd"].copy()
        with pytest.raises(ControlInfeasible, match="active_limits=\\['left-knee:upper'\\]"):
            balance.apply(p.m, p.d, qd, dqd, balance.stance, float(saved["phase"]),
                          float(saved["period"]), saved["velocity"])
        # mj_forward refreshes the post-integration geometry in this isolated replay.
        assert balance.last_residual == pytest.approx(9.429477603406511e-5, abs=1e-12)
        np.testing.assert_array_equal(qd, saved["qd"])
        np.testing.assert_array_equal(dqd, saved["dqd"])


@pytest.mark.parametrize("stance", [-1, 1])
def test_fourier_height_band_solves_the_emitted_stance_and_swing_targets(stance):
    """Nonzero stance/yaw commands must participate in the foot constraints sent to PD."""
    p = MujocoSimulation()
    p.initialize()
    balance = FourierBalance(cartesian=True, height_min=.90)
    obs = robot.read_mujoco(p.m, p.d, _alip.Observation())
    qd, dqd = np.array(obs.motor.position), np.zeros(20)
    stance_offset = 0 if stance == -1 else 6
    qd[stance_offset] += .01
    qd[stance_offset + 2] -= .01
    qd[[1, 7]] = [.04, -.04]
    stance_targets = qd[[stance_offset, stance_offset + 1, stance_offset + 2]].copy()
    balance.apply(p.m, p.d, qd, dqd, stance, 0., .3, [0., 0.])
    roll, pitch, yaw = robot.quaternion_to_euler(*p.d.qpos[3:7])
    commanded = np.r_[p.d.qpos[:3], yaw, pitch, roll, p.d.qpos[balance.qadr]]
    coordinates, motors = [6, 7, 8, 9, 18, 19, 20, 21], [0, 1, 2, 3, 6, 7, 8, 9]
    commanded[coordinates] = qd[motors]
    commanded[[10, 22]] = 0
    commanded[[11, 23]] = -commanded[[9, 21]]
    output, jacobian = _alip.walking_kinematics(commanded, balance.heading, stance)
    np.testing.assert_allclose(output[:3], balance.start, atol=1e-5, rtol=0)
    assert .90 - 1e-5 <= output[3] <= .95 + 1e-5
    np.testing.assert_array_equal(qd[[stance_offset, stance_offset + 1, stance_offset + 2]],
                                  stance_targets)
    rates = np.zeros(30)
    rates[coordinates] = dqd[motors]
    rates[[11, 23]] = -rates[[9, 21]]
    np.testing.assert_allclose((jacobian @ rates)[:3], [0., 0., .1 * np.pi / .3],
                               atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="height interval"):
        FourierBalance(cartesian=True, height_min=.96)


@pytest.mark.parametrize("reference,mode", [("alip", "walking"), ("fourier", "fourier")])
def test_straight_command_and_evaluation_match_actual_dynamics(reference, mode):
    from src.commands.simulate import simulate
    from src.learning.baselines import make_baseline
    from src.learning.rollout import run_episode

    direct = simulate(mode=mode, straight=True, vx=1., steps=800, limit_torque=True)
    env = make_baseline(reference + "-straight", max_steps=20, initial_velocity_noise=0)
    row = run_episode(env, lambda state: np.zeros(4))
    assert direct["completed"] and row["termination_reason"] == "time_limit"
    np.testing.assert_allclose(env.physics.d.qpos[:3], direct["final_base_position"],
                               atol=1e-10, rtol=0)
    assert row["torque_limit_events"] == direct["torque_limit_events"]
    configuration = env.effective_configuration()
    expected = "fourier-straight-v2" if reference == "fourier" else "straight-v1"
    assert configuration["controller_version"] == expected
    assert direct["method_name"] == configuration["method_name"] == (
        "Fourier-LIP" if reference == "fourier" else "ALIP-FB"
    )
    if reference == "fourier":
        assert direct["com_height_interval_m"] == [.90, .95]
        assert configuration["fourier"]["com_height_min_m"] == .90
    assert configuration["learned_parameters"] is False


@pytest.mark.parametrize("reference,mode", [("alip", "walking"), ("fourier", "fourier")])
def test_original_baseline_matches_existing_command_dynamics(reference, mode):
    original = simulate(mode=mode, steps=400, vx=1.0, limit_torque=True)
    env = OriginalControllerEnv(reference, max_steps=10, initial_velocity_noise=0)
    row = run_episode(env, lambda state: np.zeros(4))
    assert original["completed"]
    assert row["termination_reason"] == "time_limit"
    np.testing.assert_allclose(env.physics.d.qpos[:3], original["final_base_position"],
                               atol=1e-12, rtol=0)
    assert row["tilt"] == pytest.approx(original["final"]["tilt"], abs=1e-12)
    assert row["torque_limit_events"] == original["torque_limit_events"]
    assert row["target_limit_events"] == 0
    with pytest.raises(ValueError, match="zero residual"):
        env.step(np.ones(4) * .001)


@pytest.mark.parametrize("reference", ["alip", "fourier"])
def test_original_baseline_uses_same_heading_boundary_and_seeded_resets(reference):
    first = OriginalControllerEnv(reference, seed=73)
    second = OriginalControllerEnv(reference, seed=73)
    for _ in range(2):
        first.reset()
        second.reset()
        np.testing.assert_array_equal(first.physics.d.qpos, second.physics.d.qpos)
        np.testing.assert_array_equal(first.physics.d.qvel, second.physics.d.qvel)
    first.physics.d.qpos[3:7] = [np.cos(.3), 0, 0, np.sin(.3)]
    assert first._reason() == "heading_boundary"


def test_original_baselines_do_not_silently_accept_an_unmatched_task():
    task = dict(reward_version="speed-v1", max_steps=3000, action_repeat=40,
                desired_velocity=[1, 0], initial_velocity_noise=.02)
    assert original_controller_settings("alip", task)["max_steps"] == 3000
    for change in (dict(reward_version="terrain-v4"), dict(limit_torque=False),
                   dict(qpos_file="different.txt"),
                   dict(terrain_config=dict(kind="rough", height=.02, seed=89))):
        with pytest.raises(ValueError, match="default torque-limited"):
            original_controller_settings("alip", {**task, **change})
