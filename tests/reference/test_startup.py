"""Smooth startup of the references and the transition into walking."""

import json

import numpy as np
import pytest

from src import robot
from src.control.straight import StraightLineFeedback
from src.learning.baselines import make_baseline
from src.native import _alip
from src.paths import feedback_config, ROOT
from src.reference.balance import FourierBalance
from src.simulation.mujoco import MujocoSimulation


def test_first_step_returns_to_regular_stance_period_and_resets():
    control = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    control["walking_parameters"]["first_step_scale_"] = .5
    tracking = feedback_config("straight_alip")
    env = make_baseline("alip-straight", control_config=control, tracking_config=tracking,
                        initial_velocity_noise=0, desired_velocity=[0, 0])
    # Fixed-pose clock probes test scheduling only, not physical locomotion.
    for _ in range(2):
        env.reset()
        for time_s, stance in [(0., -1), (.119, -1), (.121, 1), (.359, 1), (.362, -1)]:
            env.physics.d.time = time_s
            env._reference()
            assert env.stance == stance


def test_lateral_integral_corrects_bias_without_windup_and_resets():
    config = feedback_config("straight_fourier")
    config["lateral_ki_per_s"] = .3
    feedback = StraightLineFeedback(config)
    q = np.array([0., 0., 1., 1., 0., 0., 0.])
    v = np.zeros(6)
    feedback.update(0., q, v, [2., 0.])
    q[1] = .05
    first, _ = feedback.update(.02, q, v, [2., 0.])
    for step in range(2, 501):
        command, _ = feedback.update(step * .02, q, v, [2., 0.])
    assert command[1] < first[1] < 0
    assert abs(command[1]) <= config["lateral_limit_m_s"]
    held = feedback.lateral_integral
    q[1] = 10.
    for step in range(501, 551):
        command, _ = feedback.update(step * .02, q, v, [2., 0.])
    assert feedback.lateral_integral == held
    assert command[1] == -config["lateral_limit_m_s"]
    feedback.reset()
    assert feedback.lateral_integral == 0
    np.testing.assert_array_equal(feedback.update(0., q, v, [2., 0.])[0], [0., 0.])


@pytest.mark.parametrize("time_s", [0., .24, .48])
def test_height_transition_issues_consistent_position_and_velocity(time_s):
    physics = MujocoSimulation()
    physics.initialize()
    balance = FourierBalance(height=.85, cartesian=True, coupled_stance=True,
                             height_transition_seconds=.48)
    obs = robot.read_mujoco(physics.m, physics.d, _alip.Observation())
    qd, dqd = np.array(obs.motor.position), np.zeros(20)
    balance.apply(physics.m, physics.d, qd, dqd, -1, 0., .24, [0., 0.])
    start = balance.initial_height
    qd, dqd = np.array(obs.motor.position), np.zeros(20)
    physics.d.time = time_s
    balance.apply(physics.m, physics.d, qd, dqd, -1, .25, .24, [0., 0.])
    roll, pitch, yaw = robot.quaternion_to_euler(*physics.d.qpos[3:7])
    q = np.r_[physics.d.qpos[:3], yaw, pitch, roll, physics.d.qpos[balance.qadr]]
    coordinates, motors = [6, 7, 8, 9, 18, 19, 20, 21], [0, 1, 2, 3, 6, 7, 8, 9]
    q[coordinates] = qd[motors]
    q[[10, 22]] = 0
    q[[11, 23]] = -q[[9, 21]]
    y, jacobian = _alip.walking_kinematics(q, balance.heading, -1)
    rates = np.zeros(30)
    rates[coordinates] = dqd[motors]
    rates[[11, 23]] = -rates[[9, 21]]
    expected_height = {0.: start, .24: (start + .85) / 2, .48: .85}[time_s]
    expected_rate = (np.pi / .96 * (.85 - start)) if time_s == .24 else 0.
    assert y[3] == pytest.approx(expected_height, abs=1e-5)
    assert (jacobian @ rates)[3] == pytest.approx(expected_rate, abs=1e-8)
    assert np.all(q[coordinates] >= balance.joint_bounds[np.array(coordinates) - 6, 0])
    assert np.all(q[coordinates] <= balance.joint_bounds[np.array(coordinates) - 6, 1])


def test_policy_phase_tracks_the_shortened_first_step():
    control = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    control["walking_parameters"]["first_step_scale_"] = .5
    env = make_baseline("pdpi", control_config=control, initial_velocity_noise=0,
                        desired_velocity=[2., 0.])
    env.reset()
    # Half of the first 0.12 s step, with a fixed pose, is phase pi.
    env.physics.d.time = .06
    state = env._state()
    np.testing.assert_allclose(state[49:51], [0., -1.], atol=1e-12, rtol=0)
