"""Fourier closure balance and support coordination."""

import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from src import robot
from src.learning.baselines import make_baseline
from src.native import _alip
from src.native import _alip as alip
from src.paths import ROOT
from src.reference.balance import FourierBalance, _swing_arc
from src.reference.fourier import FourierReference
from src.simulation.mujoco import MujocoSimulation


def test_swing_arc_preserves_endpoints_and_matches_position_derivative():
    """An outward arc has zero endpoint slopes and a velocity specified in m/s."""
    period = .265
    for phase in (0., .25, .5, .75, 1.):
        assert _swing_arc(phase, period, .004, .008) == (0., 0.)
    for start, amplitude in ((0., .004), (.75, .008)):
        assert _swing_arc(start + .125, period, .004, .008) == pytest.approx((amplitude, 0.))
        for phase in start + np.linspace(.01, .24, 24):
            delta = 1e-6
            left, right = [_swing_arc(phase + dt, period, .004, .008)[0]
                           for dt in (-delta, delta)]
            offset, rate = _swing_arc(phase, period, .004, .008)
            assert 0 < offset <= amplitude
            assert rate == pytest.approx((right - left) / (2 * delta * period))


def test_native_walking_jacobian_output_layout():
    q = np.zeros(30)
    q[[2, 6, 8, 9, 11, 18, 20, 21, 23]] = [1.04, 0.36, 0.29, 0.37, -0.37, -0.36, -0.29, -0.37, 0.37]
    for stance in (-1, 1):
        y, J = alip.walking_kinematics(q, 0.17, stance)
        assert y.shape == (4,) and J.shape == (4, 30)
        h = 1e-6
        numerical = np.column_stack(
            [
                (
                    alip.walking_kinematics(q + h * e, 0.17, stance)[0]
                    - alip.walking_kinematics(q - h * e, 0.17, stance)[0]
                )
                / (2 * h)
                for e in np.eye(30)
            ]
        )
        np.testing.assert_allclose(J, numerical, atol=1e-8, rtol=1e-6)


def test_late_search_ends_on_contact_or_timeout_and_ignores_post_contact_unloading():
    """The incoming leg can extend once. Reset the clock and search depth after exchange."""
    gait = FourierReference(balance_feedback=True)
    forces = [300., 0.]
    loads = SimpleNamespace(read=lambda m, d: forces)
    gait.balance = SimpleNamespace(stance=-1, loads=loads, search_s=0.)
    gait.touchdown_extension_s = .03
    gait.touchdown_seen = False
    gait.duration = .27

    def step(t):
        """Sample the stance clock at one time in seconds."""
        return gait._step_time(None, SimpleNamespace(time=t))

    assert step(.27) == step(.28) == .27
    assert gait.balance.search_s == pytest.approx(.01)
    forces[:] = [300., 21.]
    assert step(.281) == pytest.approx(0.)
    assert gait.stance == robot.Stance.RIGHT
    assert gait.balance.search_s == 0.
    assert step(.54) == pytest.approx(.259)
    forces[:] = [0., 300.]
    assert step(.551) == pytest.approx(0.)
    assert gait.stance == robot.Stance.LEFT
    forces[:] = [300., 0.]
    assert step(.85) == .27
    assert step(.851) == pytest.approx(0.)
    assert gait.balance.search_s == 0.
    assert gait.stance == robot.Stance.RIGHT


def test_fourier_balance_resets_with_reference():
    physics = MujocoSimulation()
    physics.initialize()
    cfg = json.loads((ROOT / "configs/fourier.json").read_text())
    reference = FourierReference(balance_feedback=True)

    def initialize():
        reference.initialize(
            cfg["fourier_coefficients"],
            cfg["initial_target_position"],
            cfg["initial_target_velocity"],
            False,
        )

    initialize()
    first = reference.update(physics.m, physics.d, (0.05, 0.0))
    targets = (first[3].copy(), first[4].copy())
    old_balance = reference.balance
    physics.d.time = 0.4
    reference.update(physics.m, physics.d, (0.05, 0.0))
    assert reference.balance.stance == 1
    initialize()
    physics.initialize()
    repeated = reference.update(physics.m, physics.d, (0.05, 0.0))
    assert reference.balance is not old_balance
    assert reference.modified_base_motion
    assert reference.balance.stance == -1
    assert reference.balance.last_residual < 1e-5
    np.testing.assert_allclose(repeated[3], targets[0], atol=1e-12)
    np.testing.assert_allclose(repeated[4], targets[1], atol=1e-12)


@pytest.mark.parametrize("stance", [-1, 1])
def test_coupled_support_issues_the_solved_position_and_velocity(stance):
    physics = MujocoSimulation()
    physics.initialize()
    physics.d.qvel[:] = np.random.default_rng(73).normal(0, .01, physics.m.nv)
    mujoco.mj_forward(physics.m, physics.d)
    obs = robot.read_mujoco(physics.m, physics.d, _alip.Observation())
    qd, dqd = np.array(obs.motor.position), np.array(obs.motor.velocity)
    initial_qd, initial_dqd = qd.copy(), dqd.copy()
    balance = FourierBalance(height=.9, cartesian=True, coupled_stance=True)
    period = .24
    balance.apply(physics.m, physics.d, qd, dqd, stance, 0., period, [0., 0.])
    roll, pitch, yaw = robot.quaternion_to_euler(*physics.d.qpos[3:7])
    q = np.r_[physics.d.qpos[:3], yaw, pitch, roll, physics.d.qpos[balance.qadr]]
    st = 6 if stance == -1 else 18
    motor = 0 if stance == -1 else 6
    assert qd[motor + 2] == pytest.approx(
        initial_qd[motor + 2] + .5 * (qd[motor + 3] - q[st + 3])
    )
    assert dqd[motor + 2] == pytest.approx(
        initial_dqd[motor + 2] + .5 * (dqd[motor + 3] - initial_dqd[motor + 3])
    )
    coordinates, motors = [6, 7, 8, 9, 18, 19, 20, 21], [0, 1, 2, 3, 6, 7, 8, 9]
    q[coordinates] = qd[motors]
    q[[10, 22]] = 0
    q[[11, 23]] = -q[[9, 21]]
    y, jacobian = _alip.walking_kinematics(q, balance.heading, stance)
    np.testing.assert_allclose(y, np.r_[balance.start, .9], atol=1e-5, rtol=0)
    wx, wy, wz = physics.d.qvel[3:6]
    angular_rates = [
        (np.sin(roll) * wy + np.cos(roll) * wz) / np.cos(pitch),
        np.cos(roll) * wy - np.sin(roll) * wz,
        wx + np.tan(pitch) * (np.sin(roll) * wy + np.cos(roll) * wz),
    ]
    rates = np.r_[physics.d.qvel[:3], angular_rates, physics.d.qvel[balance.vadr]]
    rates[coordinates] = dqd[motors]
    rates[[10, 22]] = 0
    rates[[11, 23]] = -rates[[9, 21]]
    np.testing.assert_allclose(jacobian @ rates, [0., 0., .1 * np.pi / period, 0.],
                               atol=1e-8, rtol=0)
    bounds = balance.joint_bounds[np.array(coordinates) - 6]
    assert np.all(q[coordinates] >= bounds[:, 0])
    assert np.all(q[coordinates] <= bounds[:, 1])


@pytest.mark.parametrize("profile,speed,height", [("1p5m", 1.5, .9), ("2m", 2., .85)])
def test_coordinated_profile_resets_with_its_effective_gait_and_limits(profile, speed, height):
    control = json.loads((ROOT / f"tests/data/fourier-{profile}.json").read_text())
    tracking = json.loads((ROOT / f"tests/data/fourier-tracking-{profile}.json").read_text())
    env = make_baseline("fourier-straight", control_config=control, tracking_config=tracking,
                        initial_velocity_noise=0, desired_velocity=[speed, 0], max_steps=2)
    env.reset()
    first = env.gait.target_position.copy()
    balance = env.gait.balance
    assert balance.coupled_stance and balance.height_min is None
    assert balance.height == height and env.gait.duration == .24
    env.step(np.zeros(4))
    env.reset()
    assert env.gait.balance is not balance
    np.testing.assert_allclose(env.gait.target_position, first, atol=1e-12, rtol=0)
    effective = env.effective_configuration()
    assert effective["fourier"]["height_objective"] == (
        "constant" if profile == "1p5m" else "smooth-start-to-constant"
    )
    assert effective["fourier"]["step_period"] == .24
    assert effective["fourier"]["com_height"] == height
    original = make_baseline("fourier-straight")
    np.testing.assert_array_equal(env.pd.torque_limits, original.pd.torque_limits)
    np.testing.assert_array_equal(env.target_bounds, original.target_bounds)
