"""Gymnasium adapter and the joint speed observation."""

from gymnasium.utils.env_checker import check_env
import gymnasium as gym
import numpy as np
import pytest

from src.learning.env import LocomotionEnv
from src.learning.gymnasium_env import DigitResidualEnv


def test_gymnasium_api_checker_on_real_digit_model():
    env = DigitResidualEnv(max_steps=3)
    check_env(env, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("reward_version", ["instant-v1", "filtered-v2"])
def test_adapter_preserves_core_observations_rewards_and_time_limit(reward_version):
    settings = dict(
        task_mode="velocity",
        reward_version=reward_version,
        max_steps=3,
        initial_velocity_noise=0.02,
        seed=17,
    )
    wrapped = DigitResidualEnv(**settings)
    core = LocomotionEnv(**settings)
    observed, info = wrapped.reset(seed=17)
    np.testing.assert_array_equal(observed, core.reset())
    assert info["control_dt"] == 0.02
    assert wrapped.observation_space.contains(observed)
    actions = [np.zeros(4), np.full(4, 0.003), np.array([0.002, -0.001, 0.001, -0.002])]
    saved = []
    for i, action in enumerate(actions):
        state, reward, terminal, truncated, detail = wrapped.step(action)
        expected, expected_reward, done = core.step(action)
        np.testing.assert_array_equal(state, expected)
        assert reward == expected_reward
        assert detail == core.last_info
        assert terminal is False
        assert truncated == done == (i == 2)
        saved.append((state, state.copy(), detail, detail.copy()))
    for state, original, detail, original_detail in saved:
        np.testing.assert_array_equal(state, original)
        assert detail == original_detail
    with pytest.raises(RuntimeError, match="Reset"):
        wrapped.step(np.zeros(4))


def test_seeded_reset_restarts_noise_and_unseeded_reset_continues_sequence():
    env = DigitResidualEnv(max_steps=2)
    assert env.core.rng is env.np_random
    first, _ = env.reset(seed=31)
    next_observation, _ = env.reset()
    repeated, _ = env.reset(seed=31)
    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, next_observation)
    assert env.core.rng is env.np_random


def test_rescaled_actions_remain_explicit_and_physical_failures_terminate():
    core_env = DigitResidualEnv(max_steps=10)
    env = gym.wrappers.RescaleAction(core_env, -1, 1)
    env.reset(seed=7)
    env.step(np.ones(4))
    np.testing.assert_allclose(core_env.core.last_action, 0.02, rtol=0, atol=1e-12)
    core_env.core.physics.d.qpos[1] = core_env.core.initial_xyz[1] + 0.31
    _, _, terminated, truncated, info = env.step(np.zeros(4))
    assert terminated and not truncated
    assert info["termination_reason"] == "lateral_boundary"


def test_scheduled_gymnasium_matches_policy_env():
    """The same scheduled control and action give identical physics and termination."""
    import json

    from src.learning.baselines import policy_env
    from src.paths import CONFIGS

    task = dict(reference="alip", task_mode="velocity", reward_version="speed-yaw-v1",
                action_layout="combined-v1", action_limit=1., desired_velocity=[2., 0.],
                control_config=json.loads((CONFIGS / "training/policy-schedule.json").read_text()),
                seed=42, initial_velocity_noise=.02, max_steps=1)
    gym_env = DigitResidualEnv(**task)
    core = policy_env(**task)
    np.testing.assert_array_equal(gym_env.reset(seed=42)[0], core.reset())
    action = np.linspace(-.1, .1, 6)
    obs, reward, terminal, truncated, _ = gym_env.step(action)
    expected, expected_reward, done = core.step(action)
    np.testing.assert_array_equal(obs, expected)
    assert reward == expected_reward
    assert (terminal, truncated) == (core.last_info["terminated"], core.last_info["truncated"])
    assert done == (terminal or truncated)
