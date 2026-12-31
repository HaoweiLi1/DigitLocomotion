"""Frozen CPU-policy validation isolated from the training random streams and environment."""

from copy import deepcopy
import random

import numpy as np
import torch

from src.learning.baselines import policy_env
from src.learning.evaluation import summarize_episodes
from src.learning.rollout import EpisodeMetrics, run_episode
from src.learning.curriculum import scenario_task


def _pooled_rows(agent, tasks: list[dict], episodes: int, pool) -> list[list[dict]]:
    """Run each task's episode sequence on a pool worker; return episode rows by task."""
    rows = [[] for _ in tasks]
    for start in range(0, len(tasks), len(pool)):
        chunk = dict(enumerate(tasks[start:start + len(pool)]))
        for episode in range(episodes):
            states = pool.reset({i: None if episode else task for i, task in chunk.items()})
            metrics = {
                i: EpisodeMetrics(task["desired_velocity"], task["action_limit"], task["max_steps"])
                for i, task in chunk.items()
            }
            while states:
                actions = {
                    i: np.asarray(agent.choose_action(state, 0, True), dtype=np.float64)
                    for i, state in states.items()
                }
                for i, (state, reward, done, info) in pool.step(actions).items():
                    metrics[i].add(actions[i], reward, info)
                    states[i] = state
                    if done:
                        rows[start + i].append(metrics[i].finish(info))
                        del states[i]
    return rows


def validate_policy(
    agent, task: dict, seeds: list[int], episodes: int = 1, scenarios: list[dict] | None = None,
    pool=None,
) -> dict:
    """Evaluate an existing DDPG/TD3/PPO agent on fresh environments without changing training.

    Each seed defines a sequence of initial conditions, with deterministic frozen actions.
    An environment pool runs the seed and scenario cases side by side with the same episodes.
    Python, NumPy and CPU PyTorch RNG states and the actor's train/eval mode are restored even
    on failure. GPU validation is not implemented by the current CPU-only training workflow.
    """
    if episodes <= 0 or not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Positive episode count and unique nonnegative validation seeds required")
    if agent.device.type != "cpu":
        raise ValueError("Frozen validation currently supports CPU agents")
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    actor_training = agent.actor.training
    before = {name: value.detach().clone() for name, value in agent.actor.state_dict().items()}
    learn_steps = agent.learn_steps
    rows, by_seed = [], {}
    cases = [
        scenario_task({**deepcopy(task), "seed": seed}, scenario)
        for seed in seeds for scenario in scenarios or [{}]
    ]
    try:
        pooled = None
        if pool is not None:
            with torch.no_grad():
                pooled = iter(_pooled_rows(agent, cases, episodes, pool))
        cases = iter(cases)
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            seed_rows = []
            for scenario_index, scenario in enumerate(scenarios or [{}]):
                case = next(cases)
                if pooled is None:
                    env = policy_env(**case)
                    with torch.no_grad():
                        case_rows = [
                            run_episode(env, lambda state: agent.choose_action(state, 0, True))
                            for _ in range(episodes)
                        ]
                else:
                    case_rows = next(pooled)
                metadata = dict(scenario=scenario_index) if scenarios is not None else {}
                seed_rows.extend(
                    dict(episode=episode, evaluation_seed=seed, **metadata, **row)
                    for episode, row in enumerate(case_rows)
                )
            rows.extend(seed_rows)
            by_seed[str(seed)] = summarize_episodes(seed_rows)
        if agent.learn_steps != learn_steps or any(
            not torch.equal(before[name], value) for name, value in agent.actor.state_dict().items()
        ):
            raise RuntimeError("Validation changed the policy or its update count")
        return dict(episodes=rows, by_seed=by_seed, aggregate=summarize_episodes(rows))
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        agent.actor.train(actor_training)
