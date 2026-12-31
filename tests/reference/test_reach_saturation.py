"""Opt-in reach saturation leaves nominal walking unchanged and degrades unreachable IK targets."""

import json

import numpy as np
import pytest

from src import robot
from src.native import _alip
from src.learning.baselines import baseline_policy, make_baseline, policy_env
from src.paths import CONFIGS
from src.walking import method_config
from src.reference.alip import AlipReference, ControlInfeasible
from src.reference.balance import FourierBalance
from src.reference.fourier import FourierReference
from src.simulation.mujoco import MujocoSimulation

VERSION = "support-height-v1"
METHODS = {
    "pdpi": ("alip-pdpi", "feedback_config"),
    "alip-straight": ("alip-fb", "tracking_config"),
    "fourier-straight": ("fourier-lip", "tracking_config"),
}


def load(name):
    return json.loads((CONFIGS / f"training/{name}.json").read_text())


def scheduled(method, setting=None, **kwargs):
    """Create a scheduled 2.0 m/s task; `setting` adds the reach_saturation key."""
    if method == "policy":
        control = {**load("policy-schedule"), **(setting or {})}
        env = policy_env(reference="alip", task_mode="velocity", reward_version="speed-yaw-v1",
                         action_limit=1., desired_velocity=[2., 0.], control_config=control,
                         seed=101, **kwargs)
        return env, lambda state: np.zeros(env.action_dim)
    gait, key = METHODS[method]
    spec = method_config(gait, "demo")
    env = make_baseline(method, desired_velocity=[2., 0.], seed=101,
                        control_config={**spec["control"], **(setting or {})},
                        **{key: spec["feedback"]}, **kwargs)
    return env, baseline_policy(env)


@pytest.mark.parametrize("value", ["support-height-v2", True, None])
def test_only_the_declared_version_is_accepted(value):
    for method in ("pdpi", "fourier-straight"):
        with pytest.raises(ValueError, match="reach_saturation must be support-height-v1"):
            scheduled(method, {"reach_saturation": value}, max_steps=1)
    with pytest.raises(ValueError, match="reach_saturation must be support-height-v1"):
        FourierReference(balance_feedback=True, control_config={"reach_saturation": value})
    if value is not None:
        with pytest.raises(ValueError, match="Reach saturation must be support-height-v1"):
            AlipReference(reach_saturation=value)


def test_saturation_requires_the_uncoordinated_and_coordinated_fourier_solves():
    with pytest.raises(ValueError, match="uncoordinated walking IK"):
        AlipReference(init_ctrl_mode=0, reach_saturation=VERSION)
    with pytest.raises(ValueError, match="coordinated Cartesian task"):
        FourierBalance(cartesian=True, reach_saturation=True)
    reference = FourierReference(balance_feedback=True,
                                 control_config={"reach_saturation": VERSION})
    config = json.loads((CONFIGS / "fourier.json").read_text())
    with pytest.raises(ValueError, match="requires coordinated straight Fourier"):
        reference.initialize(config["fourier_coefficients"], config["initial_target_position"],
                             config["initial_target_velocity"])


@pytest.mark.parametrize("method", [*METHODS, "policy"])
def test_nominal_walking_is_identical_and_reports_the_setting(method):
    rollouts = []
    for setting in (None, {"reach_saturation": VERSION}):
        env, policy = scheduled(method, setting, max_steps=20)
        state, states, done = env.reset(), [], False
        gait = env.gait.controller if env.reference == "alip" else env.gait.balance
        enabled = gait.saturate_walking_ik if env.reference == "alip" else gait.reach_saturation
        assert enabled is (setting is not None)
        while not done:
            state, _, done = env.step(policy(state))
            states.append(np.r_[env.physics.d.qpos, env.physics.d.qvel])
        rollouts.append(np.asarray(states))
        configuration = env.effective_configuration()
        if setting is None:
            assert "reach_saturation" not in configuration
            assert "reach_saturation_steps" not in env.last_info
        else:
            assert configuration["reach_saturation"] == VERSION
            assert env.last_info["reach_saturation_steps"] == 0
    assert len(rollouts[0]) == 20
    np.testing.assert_array_equal(rollouts[0], rollouts[1])


def test_native_saturation_replaces_the_classified_failure_and_resets_its_count():
    # Reproduce the standing IK fixture without the scheduled height blend, which
    # otherwise overwrites the deliberately unreachable target on the first tick.
    schedule = method_config("alip-pdpi", "demo")["control"]["speed_schedule"]
    del schedule["height_transition_s"]
    for setting in (None, {"reach_saturation": VERSION}):
        control = {"speed_schedule": schedule, **(setting or {})}
        env, policy = scheduled("pdpi", control, max_steps=2)
        state = env.reset()
        # No support-leg pose carries the COM 1.3 m above the stance toe.
        env.gait.controller.walking_height = 1.3
        env.step(policy(state))
        if setting is None:
            assert env.last_info["termination_reason"] == "control_infeasible"
            assert "stance_knee:upper" in env.last_info["control_failure"]
            continue
        assert env.last_info["termination_reason"] is None
        assert env.last_info["control_failure"] is None
        assert env.last_info["reach_saturation_steps"] == env.action_repeat
        assert env.gait.controller.walking_ik_failure == ""
        env.reset()
        assert env.gait.controller.reach_saturation_steps == 0


@pytest.mark.parametrize("stance", [-1, 1])
def test_fourier_saturation_holds_the_support_knee_and_bisects_the_swing_target(stance):
    physics = MujocoSimulation()
    physics.initialize(qpos_initial_filename="")
    m, d = physics.m, physics.d
    motors = np.asarray(robot.read_mujoco(m, d, _alip.Observation()).motor.position).copy()
    support, swing = (3, 9) if stance == -1 else (9, 3)
    knee_joints = {3: 3, 9: 15}  # Knee motor index to its row of the balance joint bounds.

    def apply(height, velocity, phase, saturate):
        balance = FourierBalance(height=height, cartesian=True, coupled_stance=True,
                                 reach_saturation=saturate)
        qd, dqd = motors.copy(), np.zeros(20)
        balance.apply(m, d, qd, dqd, stance, phase, .3, velocity)
        return balance, qd, dqd

    # Unreachable COM height at mid-swing, then a landing beyond the extended swing leg.
    cases = {"height": (1.3, [0., 0.], .5), "swing": (.95, [9., 0.], .95)}
    for case in cases.values():
        with pytest.raises(ControlInfeasible, match="did not converge"):
            apply(*case, False)
    balance, qd, dqd = apply(*cases["height"], True)
    assert balance.reach_saturation_steps == 1 and balance.last_residual < 1e-5
    assert qd[support] in balance.joint_bounds[knee_joints[support]] and dqd[support] == 0
    assert np.isfinite(qd).all() and np.isfinite(dqd).all() and dqd[swing] != 0
    balance, qd, dqd = apply(*cases["swing"], True)
    assert balance.reach_saturation_steps == 1 and balance.last_residual < 1e-5
    lower, upper = balance.joint_bounds[knee_joints[swing]]
    assert lower <= qd[swing] <= upper and dqd[swing] == 0
    assert np.isfinite(qd).all() and np.isfinite(dqd).all() and dqd[support] != 0
