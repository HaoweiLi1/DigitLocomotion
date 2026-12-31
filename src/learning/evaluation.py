"""Aggregate frozen-policy episodes without changing their task or failure criteria."""

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

LEGACY_SELECTION_RULE = "completion-tracking-v1"
DEFAULT_SELECTION_RULE = "completion-duration-v2"
SELECTION_RULES = (LEGACY_SELECTION_RULE, DEFAULT_SELECTION_RULE)


def comparison_task(checkpoints: Sequence[Mapping], max_steps: int | None = None) -> dict:
    """Require matching saved task/controller contracts, apart from evaluation seed/duration.

    Legacy weights without complete task snapshots remain evaluable with the existing CLI but
    cannot silently enter this matched comparison. Explicit duration overrides apply to all.
    """
    if not checkpoints:
        raise ValueError("Provide at least one checkpoint")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("Positive episode duration required")
    required = {
        "reference",
        "task_mode",
        "reward_version",
        "max_steps",
        "action_repeat",
        "action_limit",
        "desired_velocity",
        "initial_velocity_noise",
        "control_config",
    }
    tasks = []
    for checkpoint in checkpoints:
        task = dict(checkpoint.get("config", {}).get("task", {}))
        missing = required - task.keys()
        if missing:
            raise ValueError(f"Checkpoint lacks saved comparison settings: {sorted(missing)}")
        task.pop("seed", None)
        if max_steps is not None:
            task["max_steps"] = max_steps
        tasks.append(task)
    if any(task != tasks[0] for task in tasks[1:]):
        raise ValueError(
            "Checkpoints have different task/controller settings; compare them separately"
        )
    return tasks[0]


def summarize_episodes(episodes: Sequence[Mapping]) -> dict:
    """Summarize equally weighted episodes; lengths are seconds, distances metres, tilt radians.

    Cycle errors are available only after a complete gait cycle. Their count is returned so an
    early failure cannot be mistaken for a fully measured tracking result. Standard deviation
    describes evaluation episodes, not variability across independent training seeds.
    """
    if not episodes:
        raise ValueError("Cannot summarize an empty evaluation")
    reasons = Counter(row["termination_reason"] for row in episodes)
    cycles = [
        row["cycle_velocity_rmse"] for row in episodes if row["cycle_velocity_rmse"] is not None
    ]
    speeds = [row["mean_forward_speed"] for row in episodes]

    def mean(key):
        return np.mean([row[key] for row in episodes], axis=0).tolist()

    summary = dict(
        episodes=len(episodes),
        full_duration_count=reasons["time_limit"],
        full_duration_rate=reasons["time_limit"] / len(episodes),
        goal_count=reasons["goal_reached"],
        termination_reasons=dict(reasons),
        mean_duration_seconds=mean("duration_seconds"),
        mean_forward_speed=mean("mean_forward_speed"),
        forward_speed_episode_std=float(np.std(speeds, ddof=1)) if len(speeds) > 1 else None,
        mean_velocity_rmse=mean("velocity_rmse"),
        mean_filtered_velocity_rmse=mean("filtered_velocity_rmse"),
        mean_cycle_velocity_rmse=np.mean(cycles, axis=0).tolist() if cycles else None,
        episodes_with_cycle_metrics=len(cycles),
        max_lateral_offset=max(row["max_lateral_offset"] for row in episodes),
        max_tilt_radians=max(row["max_tilt"] for row in episodes),
        mean_action_bound_fraction=mean("action_bound_fraction"),
        mean_torque_saturation_fraction=mean("torque_saturation_fraction"),
        mean_score=mean("score"),
        total_control_steps=sum(row["steps"] for row in episodes),
        total_physics_steps=sum(row["physics_steps"] for row in episodes),
    )
    if all("terrain_end_crossed" in row for row in episodes):
        summary["terrain_traversed_count"] = sum(row["terrain_end_crossed"] for row in episodes)
        summary["terrain_traversed_and_completed_count"] = sum(
            row["terrain_end_crossed"] and row["termination_reason"] == "time_limit"
            for row in episodes
        )
        summary["terrain_contact_steps"] = sum(row["terrain_contact_steps"] for row in episodes)
    if all("max_heading_error_radians" in row for row in episodes):
        summary["max_heading_error_radians"] = max(
            row["max_heading_error_radians"] for row in episodes
        )
    for name in ("first", "second"):
        key = f"{name}_half_mean_forward_speed"
        if all(key in row for row in episodes):
            measured = [row[key] for row in episodes if row[key] is not None]
            summary[f"mean_{name}_half_forward_speed"] = (
                float(np.mean(measured)) if measured else None
            )
            summary[f"episodes_with_{name}_half_metrics"] = len(measured)
    return summary


def require_test_seeds(checkpoints: Sequence[Mapping], seeds: Sequence[int]) -> None:
    """Keep a benchmark separate from known training and checkpoint-selection random seeds."""
    for checkpoint in checkpoints:
        training_seed = checkpoint.get("config", {}).get("task", {}).get("seed")
        used = set(checkpoint.get("selection", {}).get("validation_seeds", []))
        used.update(checkpoint.get("training_protocol", {}).get("validation_seeds", []))
        settings = checkpoint.get("training_state", {}).get("context", {}).get("settings", {})
        if settings.get("validation_every"):
            used.update(settings["validation_seeds"])
        if training_seed is not None:
            used.add(training_seed)
        if used & set(seeds):
            raise ValueError("Benchmark test seeds overlap training or checkpoint validation seeds")


def selection_key(summary: Mapping, rule: str = DEFAULT_SELECTION_RULE) -> tuple:
    """Rank matched velocity-task candidates; larger tuples are better, exact ties stay earlier.

    V2 compares mean duration (seconds) after tied completion rates below one, before tracking.
    Fully completed candidates retain V1's tracking/drift/saturation order. Compare the same
    seeds, episode counts and horizon; missing cycle measurements lose a tracking tie. V1 is
    retained for historical replay and continuation of snapshots without a saved rule version.
    """
    if rule not in SELECTION_RULES:
        raise ValueError(f"Unknown selection rule: {rule}")
    cycle_error = summary["mean_cycle_velocity_rmse"]
    key = (
        summary["full_duration_rate"],
        -float(cycle_error[0]) if cycle_error is not None else -float("inf"),
        -summary["max_lateral_offset"],
        -summary["mean_action_bound_fraction"],
    )
    if rule == LEGACY_SELECTION_RULE:
        return key
    duration = summary["mean_duration_seconds"] if summary["full_duration_rate"] < 1 else 0.0
    return (key[0], duration, *key[1:])
