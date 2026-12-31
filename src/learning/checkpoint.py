"""CPU training snapshots that continue at a completed episode boundary."""

from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch

from src.learning.ppo import PPOAgent
from src.learning.ddpg import DDPGAgent


TRAINING_FORMAT = "DigitLocomotion episode-boundary training v1"
REPLAY_ARRAYS = (
    "state_memory",
    "action_memory",
    "reward_memory",
    "next_state_memory",
    "bootstrap_mask",
)


@torch.no_grad()
def initialize_independent_actor(agent: DDPGAgent) -> None:
    """Start a fresh combined MLP at zero residual, preserving SAC's learned scale head."""
    if agent.config.get("actor_backbone") != "tanh-mlp" or agent.actor.feature_skip is None:
        raise ValueError("Independent initialization requires a scheduled MLP with yaw skip")
    output = agent.actor.mean[-1]
    output.weight.zero_()
    output.bias.zero_()
    agent.actor.feature_skip.zero_()
    if ("actor", "target_actor") in agent.target_pairs:
        agent.target_actor.load_state_dict(agent.actor.state_dict())


def initialize_speed_actor(
    path: Path, agent: PPOAgent | DDPGAgent, task: dict, *, retain: bool = False
) -> str:
    """Transfer compatible speed means or retain the full same-algorithm actor."""
    payload = torch.load(path, map_location=agent.device, weights_only=True)
    config = payload.get("config", {})
    source = config.get("task", {})
    if payload.get("format") != agent.checkpoint_format:
        raise ValueError("Actor initialization requires the same algorithm and matching speed task")
    if config.get("action_transform", "tanh") != agent.config.get("action_transform", "tanh"):
        raise ValueError("Actor initialization contract mismatch: action_transform")
    if (isinstance(agent, DDPGAgent)
            and agent.config.get("actor_backbone") == "tanh-mlp"):
        keys = (
            "input_dims", "fc_dims", "n_actions", "action_limit", "feature_skip",
        )
        if (config.get("actor_backbone") != "tanh-mlp"
                or source.get("reward_version") != "speed-yaw-v1"
                or task.get("reward_version") != source.get("reward_version")
                or any(config.get(key) != agent.config.get(key) for key in keys)
                or any(source.get(key) != task.get(key) for key in
                       ("reference", "action_repeat", "control_config",
                        "path_feedback", "action_layout"))):
            raise ValueError("Mean transfer requires matching speed task and actor contracts")
        if retain:
            agent.actor.load_state_dict(payload["actor"])
        else:
            state = agent.actor.state_dict()
            state.update({key: value for key, value in payload["actor"].items()
                          if key != "log_std" and not key.startswith("log_std_head.")})
            agent.actor.load_state_dict(state)
        if ("actor", "target_actor") in agent.target_pairs:
            agent.target_actor.load_state_dict(agent.actor.state_dict())
        if retain:
            return "same-actor-fresh-critics-v1"
        return "speed-yaw-v1-mean-to-offpolicy-fresh-critic-v1"
    if source.get("reward_version") == "speed-v1":
        keys = ("input_dims", "fc_dims", "n_actions", "action_limit", "feature_skip")
        if (task.get("reward_version") != source.get("reward_version")
                or any(config.get(key) != agent.config.get(key) for key in keys)
                or any(source.get(key) != task.get(key) for key in
                       ("reference", "action_repeat", "control_config",
                        "path_feedback", "action_layout"))):
            raise ValueError("Speed actor transfer requires matching action and controller contracts")
        if isinstance(agent, DDPGAgent):
            state = agent.actor.state_dict()
            state.update({key: value for key, value in payload["actor"].items()
                          if not key.startswith("log_std_head.")})
            agent.actor.load_state_dict(state)
            if ("actor", "target_actor") in agent.target_pairs:
                agent.target_actor.load_state_dict(agent.actor.state_dict())
            return f"{source['reward_version']}-offpolicy-mean-only-transfer"
        # Fresh exploration is intentional; copy deterministic means, not optimizer or log_std.
        state = agent.actor.state_dict()
        state.update({key: value for key, value in payload["actor"].items() if key != "log_std"})
        agent.actor.load_state_dict(state)
        return "speed-v1-mean-only-transfer"
    raise ValueError("Speed actor initialization requires matching supported speed tasks")


def initialize_terrain_actor(path: Path, agent: PPOAgent, task: dict) -> str:
    """Copy the terrain-v4 actor into a fresh PPO learner with matching dimensions."""
    payload = torch.load(path, map_location=agent.device, weights_only=True)
    config = payload.get("config", {})
    source_task = config.get("task", {})
    if config.get("action_transform", "tanh") != agent.config.get("action_transform", "tanh"):
        raise ValueError("Actor initialization contract mismatch: action_transform")
    if (payload.get("format") != PPOAgent.checkpoint_format
            or source_task.get("reward_version") != "terrain-v4"
            or task.get("reward_version") != "terrain-v4"):
        raise ValueError("Actor initialization requires a terrain-v4 PPO policy and target")
    if config.get("feature_skip") != agent.config.get("feature_skip"):
        raise ValueError("Actor initialization contract mismatch: feature_skip")
    for key in ("input_dims", "fc_dims", "n_actions", "action_limit"):
        if config.get(key) != agent.config[key]:
            raise ValueError(f"Actor initialization contract mismatch: {key}")
    for key in ("reference", "action_repeat", "action_limit"):
        if source_task.get(key) != task.get(key):
            raise ValueError(f"Actor initialization task mismatch: {key}")
    agent.actor.load_state_dict(payload["actor"])
    return "actor-only-transfer-v1"


def save_training_checkpoint(path: Path, agent, env, context: dict) -> None:
    """Atomically save an evaluation-compatible policy plus CPU continuation state.

    Call after a physical termination or time limit, before the next reset. ``context`` owns
    the loop settings, completed episode/decision counters and validation selection state.
    Mid-episode physics state is deliberately not serialized. A training-budget cutoff alone
    is not an episode boundary. Only tensors and Python primitives enter the checkpoint.
    """
    if agent.device.type != "cpu":
        raise ValueError("Training snapshots currently support CPU agents")
    if not (env.last_info.get("terminated") or env.last_info.get("truncated")):
        raise ValueError("Training snapshots require a completed episode boundary")
    numpy_state = np.random.get_state()
    state = dict(
        format=TRAINING_FORMAT,
        context=deepcopy(context),
        rng=dict(
            python=random.getstate(),
            numpy=(
                numpy_state[0],
                torch.from_numpy(numpy_state[1].astype(np.int64)),
                *numpy_state[2:],
            ),
            torch=torch.get_rng_state(),
            environment=deepcopy(env.rng.bit_generator.state),
        ),
        network_modes={
            name: getattr(agent, name).training
            for name in (
                ("actor", "critic") if isinstance(agent, PPOAgent) else agent.network_names
            )
        },
    )
    if isinstance(agent, PPOAgent):
        state["sampling"] = dict(
            kind="rollout",
            transitions=[
                (torch.from_numpy(row[0].copy()), torch.from_numpy(row[1].copy()), *row[2:])
                for row in agent.rollout
            ],
        )
    else:
        memory = agent.memory
        size = min(memory.count, memory.capacity)
        state["sampling"] = dict(
            kind="replay",
            capacity=memory.capacity,
            count=memory.count,
            noise_sigma=agent.noise.sigma,
            arrays={
                name: torch.from_numpy(getattr(memory, name)[:size].copy())
                for name in REPLAY_ARRAYS
            },
        )
        if memory.retention is not None:
            state["sampling"]["strata"] = memory.retention.snapshot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    # Reuse each algorithm's policy/optimizer format and keep published evaluation loaders valid.
    agent.save_checkpoint(temporary)
    payload = torch.load(temporary, map_location="cpu", weights_only=True)
    payload["training_state"] = state
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_training_checkpoint(path: Path, agent, env) -> dict:
    """Restore an already constructed CPU agent and the RNG for its next environment reset.

    Construct the agent/environment with the saved configuration first. Restore RNGs last,
    after constructors and loaders have consumed any randomness. Returns the saved loop context.
    """
    if agent.device.type != "cpu":
        raise ValueError("Training snapshots currently support CPU agents")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("training_state", {})
    if state.get("format") != TRAINING_FORMAT:
        raise ValueError("Checkpoint has no supported episode-boundary training state")
    if payload["config"] != agent.config:
        raise ValueError("Resume requires the saved agent and task configuration")
    sampling = state["sampling"]
    if isinstance(agent, PPOAgent):
        if sampling["kind"] != "rollout":
            raise ValueError("PPO resume requires its unfinished rollout")
        transitions = sampling["transitions"]
        if len(transitions) >= agent.rollout_steps:
            raise ValueError("Saved PPO rollout should have been updated before checkpointing")
        for row in transitions:
            if row[0].shape != (agent.config["input_dims"],) or row[1].shape != (
                agent.config["n_actions"],
            ):
                raise ValueError("Saved PPO transition dimensions differ from the policy")
    else:
        memory = agent.memory
        if sampling["kind"] != "replay" or sampling["capacity"] != memory.capacity:
            raise ValueError("Resume replay capacity differs from the saved configuration")
        count = sampling["count"]
        if not isinstance(count, int) or count < 0:
            raise ValueError("Invalid replay transition count")
        size = min(count, memory.capacity)
        for name in REPLAY_ARRAYS:
            target = getattr(memory, name)
            saved = sampling["arrays"][name]
            if saved.shape != target[:size].shape or saved.numpy().dtype != target.dtype:
                raise ValueError(f"Saved replay array contract differs: {name}")
    agent.load_checkpoint(path)
    if isinstance(agent, PPOAgent):
        agent.rollout = [
            (row[0].numpy().copy(), row[1].numpy().copy(), *row[2:]) for row in transitions
        ]
    else:
        for name in REPLAY_ARRAYS:
            target = getattr(memory, name)
            target.fill(0)
            target[:size] = sampling["arrays"][name].numpy()
        memory.count = count
        if memory.retention is not None:
            memory.retention.restore(sampling["strata"], count)
        agent.noise.sigma = sampling["noise_sigma"]
    for name, training in state["network_modes"].items():
        getattr(agent, name).train(training)
    rng = state["rng"]
    random.setstate(rng["python"])
    numpy_state = rng["numpy"]
    np.random.set_state(
        (numpy_state[0], numpy_state[1].numpy().astype(np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(rng["torch"])
    env.rng.bit_generator.state = rng["environment"]
    return state["context"]
