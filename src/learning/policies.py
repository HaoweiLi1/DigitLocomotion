"""Load frozen CPU policies with their complete saved residual-task contract."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch

from src.learning.ddpg import DDPGAgent
from src.learning.evaluation import comparison_task
from src.learning.features import validate_combined_layout
from src.learning.ppo import PPOAgent
from src.learning.td3 import TD3Agent
from src.learning.sac import SACAgent


ALGORITHMS = {"ddpg": DDPGAgent, "td3": TD3Agent, "ppo": PPOAgent, "sac": SACAgent}


@dataclass
class FrozenPolicy:
    """One loaded agent, its algorithm name and a separate copy of the task configuration."""

    agent: DDPGAgent | PPOAgent
    algorithm: str
    task: dict


def load_frozen_policy(path: Path) -> FrozenPolicy:
    """Load a supported policy on CPU, rejecting incomplete task snapshots.

    Actions retain saved task units: residual angles or normalized speed-v1 corrections.
    Gradient computation is disabled on
    every network; no replay/rollout restoration or learning takes place.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    matches = [
        name for name, cls in ALGORITHMS.items() if saved.get("format") == cls.checkpoint_format
    ]
    if not matches:
        raise ValueError("Unsupported frozen-policy format")
    comparison_task([saved])
    config = dict(saved["config"])
    task = deepcopy(config.pop("task"))
    validate_combined_layout(config, task)
    algorithm = matches[0]
    agent = ALGORITHMS[algorithm](**config, device="cpu")
    agent.load_checkpoint(path)
    agent.config["task"] = deepcopy(task)
    names = ("actor", "critic") if algorithm == "ppo" else agent.network_names
    for name in names:
        getattr(agent, name).requires_grad_(False)
        getattr(agent, name).eval()
    return FrozenPolicy(agent=agent, algorithm=algorithm, task=task)
