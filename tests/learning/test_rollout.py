"""Reusable rollouts match the released CLI and preserve random state during validation."""

from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch

from src.commands.train import main
from src.learning.ddpg import DDPGAgent
from src.learning.ppo import PPOAgent
from src.learning.td3 import TD3Agent
from src.learning.validation import validate_policy
from src.paths import ROOT


def published_agent(algorithm="ppo"):
    path = ROOT / "models/checkpoints/auxiliary" / f"{algorithm}-slow.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(saved["config"])
    task = config.pop("task")
    cls = {"ddpg": DDPGAgent, "td3": TD3Agent, "ppo": PPOAgent}[algorithm]
    agent = cls(**config, device="cpu")
    agent.load_checkpoint(path)
    return agent, deepcopy(task)


@pytest.mark.parametrize("algorithm", ["ddpg", "td3", "ppo"])
def test_shared_rollout_matches_existing_cli_episode_metrics(tmp_path, algorithm):
    output = tmp_path / "original-cli"
    assert (
        main(
            evaluate=True,
            argv=[
                "--checkpoint",
                str(ROOT / "models/checkpoints/auxiliary" / f"{algorithm}-slow.pt"),
                "--seed",
                "17",
                "--episodes",
                "1",
                "--max-steps",
                "80",
                "--output",
                str(output),
            ],
        )
        == 0
    )
    expected = json.loads((output / "report.json").read_text())["episodes"][0]
    agent, task = published_agent(algorithm)
    task["max_steps"] = 80
    result = validate_policy(agent, task, seeds=[17])
    row = result["episodes"][0]
    for name, value in expected.items():
        if name != "loss_means":
            assert row[name] == value, name


def test_validation_restores_random_streams_and_policy_mode_on_success_and_failure():
    agent, task = published_agent()
    task["max_steps"] = 2
    agent.actor.eval()
    random.seed(91)
    np.random.seed(91)
    torch.manual_seed(91)
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    expected = random.random(), np.random.random(4), torch.rand(4)
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])
    result = validate_policy(agent, task, seeds=[17, 37])
    assert result["aggregate"]["full_duration_count"] == 2
    assert agent.actor.training is False
    assert random.random() == expected[0]
    np.testing.assert_array_equal(np.random.random(4), expected[1])
    torch.testing.assert_close(torch.rand(4), expected[2], rtol=0, atol=0)
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="Reference"):
        validate_policy(agent, dict(task, reference="invalid"), seeds=[17])
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
    assert agent.actor.training is False
