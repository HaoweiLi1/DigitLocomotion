"""Continuation preserves replay wrapping, unfinished PPO batches and all CPU random streams."""

from copy import deepcopy
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.learning.checkpoint import (
    REPLAY_ARRAYS,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from src.learning.ddpg import DDPGAgent
from src.learning.env import LocomotionEnv
from src.learning.ppo import PPOAgent
from src.learning.rollout import run_episode
from src.learning.td3 import TD3Agent


def _agent(algorithm):
    config = dict(input_dims=4, fc_dims=[8, 8], n_actions=2, action_limit=0.02, batch_size=4)
    if algorithm.startswith("ppo"):
        transform = "bounded-mean-v1" if algorithm == "ppo-bounded" else "tanh"
        return PPOAgent(**config, rollout_steps=8, epochs=2, action_transform=transform)
    cls = DDPGAgent if algorithm == "ddpg" else TD3Agent
    return cls(**config, alpha=1e-3, beta=1e-3, gamma=0.99, tau=0.05, max_size=11, device="cpu")


def _advance(agent, env, begin, end):
    for step in range(begin, end):
        state, next_state = env.rng.normal(size=(2, 4))
        reward = random.random() + np.random.normal()
        episode_end = (step + 1) % 7 == 0
        if isinstance(agent, PPOAgent):
            _, latent, log_prob, value = agent.act(state)
            agent.remember(
                state, latent, log_prob, value, reward, agent.value(next_state), False, episode_end
            )
            if len(agent.rollout) >= agent.rollout_steps:
                agent.learn()
        else:
            action = agent.choose_action(state, 0, False)
            agent.remember(state, action, reward, next_state, False)
            agent.learn()
        env.last_info = dict(terminated=False, truncated=episode_end)


def _assert_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_equal(a, b)
    else:
        assert actual == expected


@pytest.mark.parametrize("algorithm", ["ddpg", "td3", "ppo", "ppo-bounded"])
def test_episode_checkpoint_matches_uninterrupted_updates(tmp_path, algorithm):
    torch.set_num_threads(1)
    random.seed(51)
    np.random.seed(51)
    torch.manual_seed(51)
    env = SimpleNamespace(rng=np.random.default_rng(51), last_info={})
    original = _agent(algorithm)
    _advance(original, env, 0, 14)
    if algorithm.startswith("ppo"):
        assert len(original.rollout) == 6
    else:
        assert original.memory.count > original.memory.capacity
    snapshot = tmp_path / "resume.pt"
    context = dict(next_episode=2, control_steps=14, best_validation=None)
    save_training_checkpoint(snapshot, original, env, context)
    _advance(original, env, 14, 21)
    final_path = tmp_path / "continuous.pt"
    original.save_checkpoint(final_path)
    expected = torch.load(final_path, weights_only=True)
    expected_sampling = (
        deepcopy(original.rollout)
        if algorithm.startswith("ppo")
        else {name: getattr(original.memory, name).copy() for name in REPLAY_ARRAYS}
    )
    expected_random = random.random(), np.random.random(4), torch.rand(4), env.rng.random(4)

    resumed = _agent(algorithm)
    new_env = SimpleNamespace(rng=np.random.default_rng(999), last_info={})
    assert restore_training_checkpoint(snapshot, resumed, new_env) == context
    _advance(resumed, new_env, 14, 21)
    resumed.save_checkpoint(tmp_path / "continued.pt")
    _assert_equal(torch.load(tmp_path / "continued.pt", weights_only=True), expected)
    actual_sampling = (
        resumed.rollout
        if algorithm.startswith("ppo")
        else {name: getattr(resumed.memory, name) for name in REPLAY_ARRAYS}
    )
    _assert_equal(actual_sampling, expected_sampling)
    _assert_equal(
        (random.random(), np.random.random(4), torch.rand(4), new_env.rng.random(4)),
        expected_random,
    )
    # A continuation checkpoint remains readable by the published frozen-policy loader.
    evaluator = _agent(algorithm)
    evaluator.load_checkpoint(snapshot)
    assert evaluator.learn_steps < resumed.learn_steps


def test_resume_requires_training_state_and_completed_episode(tmp_path):
    agent = _agent("ppo")
    env = SimpleNamespace(rng=np.random.default_rng(7), last_info={})
    with pytest.raises(ValueError, match="completed episode"):
        save_training_checkpoint(tmp_path / "mid-episode.pt", agent, env, {})
    policy = Path(tmp_path / "policy.pt")
    agent.save_checkpoint(policy)
    with pytest.raises(ValueError, match="no supported episode-boundary"):
        restore_training_checkpoint(policy, agent, env)


def test_episode_record_with_forward_progress_enters_a_weights_only_snapshot(tmp_path):
    """A walked episode reports a cost of transport that a weights-only load accepts."""
    env = LocomotionEnv(task_mode="velocity", reward_version="filtered-v2", max_steps=60)
    record = run_episode(env, lambda state: np.zeros(env.action_dim))
    assert type(record["mechanical_cost_of_transport"]) is float
    torch.save(dict(records=[record]), tmp_path / "records.pt")
    assert torch.load(tmp_path / "records.pt", weights_only=True)["records"] == [record]
