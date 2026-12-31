"""Explicit, budget-based task schedules with fixed observation and action semantics."""

import json
import math
from copy import deepcopy

import numpy as np

from src.learning.perturbations import PhasedPush
from src.paths import CONFIGS
from src.simulation.graded import FAMILIES, graded_config
from src.simulation.terrain import traversal_config


def scenario_task(task: dict, overrides: dict) -> dict:
    """Apply scenario-only changes; the policy, timing and termination contract stays fixed."""
    if overrides.keys() - {
        "desired_velocity", "terrain_config", "initial_velocity_noise", "model_variation"
    }:
        raise ValueError(
            "Scenarios may only change velocity, terrain, initial noise and model variation"
        )
    return {**deepcopy(task), **deepcopy(overrides)}


def validate_schedule(schedule: list) -> None:
    """Require increasing fractions ending at one and at least one task per stage."""
    previous = 0.0
    for stage in schedule:
        if set(stage) - {"until_fraction", "scenarios", "decision_weights", "max_episode_steps"} or not {
            "until_fraction", "scenarios"
        } <= stage.keys():
            raise ValueError("Each curriculum stage requires until_fraction and scenarios")
        end = stage["until_fraction"]
        if not math.isfinite(end) or not previous < end <= 1 or not stage["scenarios"]:
            raise ValueError("Curriculum fractions must increase inside (0, 1]")
        for scenario in stage["scenarios"]:
            scenario_task({}, scenario)
        if "max_episode_steps" in stage:
            cap = stage["max_episode_steps"]
            if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
                raise ValueError("Curriculum max_episode_steps must be a positive integer")
        if "decision_weights" in stage:
            weights = stage["decision_weights"]
            if (len(weights) != len(stage["scenarios"])
                    or any(not math.isfinite(w) or w <= 0 for w in weights)
                    or any(s in stage["scenarios"][:i]
                           for i, s in enumerate(stage["scenarios"]))):
                raise ValueError("Decision weights require unique scenarios and positive weights")
        previous = end
    if previous != 1:
        raise ValueError("Curriculum must cover the full training budget")


def scheduled_task(
    task: dict, schedule: list, fraction: float, episode: int, records: list | None = None,
    *, total_steps: int | None = None,
) -> dict:
    """Cycle deterministically through stage scenarios; reset noise has an episode-specific seed.

    Optional decision weights balance actual samples, not episode counts. Counts include earlier
    stages for matching scenarios; overshoot is bounded by one episode. Saved episode records
    determine continuation exactly, without another random stream or mutable sampler state.
    An optional stage episode cap also stops at the stage budget boundary. These are ordinary
    time-limit truncations; validation retains its own horizon. Uncapped schedules are unchanged.
    """
    stage = next((s for s in schedule if fraction < s["until_fraction"]), schedule[-1])
    scenarios = stage["scenarios"]
    index = episode % len(scenarios)
    if "decision_weights" in stage:
        if records is None:
            raise ValueError("Decision-balanced sampling requires completed episode records")
        counts = []
        for scenario in scenarios:
            expected = scenario_task(task, scenario)
            expected.pop("seed", None)
            expected.pop("max_steps", None)
            counts.append(sum(row["steps"] for row in records if {
                key: value for key, value in row["scenario_task"].items()
                if key not in ("seed", "max_steps")
            } == expected))
        index = min(range(len(scenarios)),
                    key=lambda i: counts[i] / stage["decision_weights"][i])
    result = scenario_task(task, scenarios[index])
    if "max_episode_steps" in stage:
        if total_steps is None or total_steps <= 0 or records is None:
            raise ValueError("Capped curricula require the total decision budget and records")
        remaining = math.ceil(stage["until_fraction"] * total_steps) - sum(
            row["steps"] for row in records
        )
        result["max_steps"] = min(result["max_steps"], stage["max_episode_steps"], remaining)
    result["seed"] = task["seed"] + 1009 * episode
    return result


def block_task(task: dict, schedule: dict, records: list) -> tuple[dict, dict, list]:
    """Resolve a serial episode and force slots from its index and completed flat decisions."""
    episode = len(records)
    offset = episode
    for block in schedule["blocks"]:
        size = len(block["scenes"])
        if offset < size * block["repeat"]:
            break
        offset -= size * block["repeat"]
    scene = block["scenes"][offset % size]
    stage = block["stage"]
    label = dict(stage=stage, block=offset // size + 1, scene=scene)
    seed = task["seed"] + 1009 * (episode + schedule.get("episode_offset", 0))
    rng = np.random.default_rng(seed)
    if scene == "flat":
        if schedule.get("mode") == "retention":
            index = offset % size
            scenario = schedule["flat_schedule"][0]["scenarios"][index]
            return dict(task, **scenario, seed=seed, max_steps=block["max_steps"]), label, []
        flat = [r for r in records if r["scene"] == "flat"]
        episode_task = scheduled_task(task, schedule["flat_schedule"], 0., episode, flat)
        if "max_steps" in block:
            episode_task["max_steps"] = block["max_steps"]
        return episode_task, label, []
    if scene != "push":
        start = rng.uniform(7., 7.6)
        if scene == "graded":
            slot = (offset // size * block["scenes"].count(scene)
                    + block["scenes"][:offset % size].count(scene))
            cycle, index = divmod(slot, len(FAMILIES))
            family = FAMILIES[index]
            requested = cycle % 2 + 1
            level = schedule["levels"][family][requested - 1]
            scene = family if level or family not in ("field", "wave", "blocks") else "rough"
            label.update(scene=scene, family=family, requested_level=requested, level=level)
            terrain = (graded_config(schedule["graded"], family, level, seed, start)
                       if level else traversal_config(schedule["course"], scene, seed, start))
        else:
            terrain = traversal_config(schedule["course"], scene, seed, start)
        return dict(task, desired_velocity=[1., 0.], terrain_config=terrain,
                    seed=seed, max_steps=1750), label, []
    mixed = stage == "mixed"
    directions = ("left", "right", "forward", "backward") if mixed else ("left", "right")
    vectors = ((0., 1., 0.), (0., -1., 0.), (1., 0., 0.), (-1., 0., 0.))
    count = sum(r["scene"] == "push" and r["stage"] == stage for r in records)
    pushes = []
    for i, slot in enumerate((10., 15., 20.), 3 * count):
        direction = i % len(directions)
        cycle = i // len(directions)
        stance = (-1, 1)[(direction + cycle) % 2]
        levels = schedule["force_n"][directions[direction]]
        phase = rng.uniform(.1, .8) if mixed else (.2, .7)[cycle // 2 % 2]
        duration = int(rng.integers(3, 8)) if mixed else 5
        if mixed:
            force = min(float(rng.choice(levels)), levels[-1] * 5 / duration)
        else:
            span = block.get("push_episodes_per_level")
            force = levels[count // span] if span else levels[0]
        vector = tuple(force * x for x in vectors[direction])
        pushes.append(PhasedPush(slot, stance, phase, duration, vector))
    return dict(task, seed=seed, desired_velocity=[2., 0.]), label, pushes


def resolve_blocks(schedule: dict, algorithm: str, resume: bool) -> int:
    """Resolve course inputs once and count the episodes in the requested blocks."""
    independent = schedule.get("mode") in ("independent", "retention")
    if independent:
        if set(schedule["levels"]) != set(FAMILIES) or any(
            len(pair) != 2 or pair[0] not in (0, 1) or pair[1] not in (0, 1, 2)
            for pair in schedule["levels"].values()
        ):
            raise ValueError("Expected two resolved training levels per family")
        if not resume:
            schedule["graded"] = json.loads((CONFIGS / schedule["graded"]).read_text())
    elif "mode" in schedule:
        raise ValueError("Unknown block training mode")
    if not resume:
        for key in ("flat_schedule", "course"):
            schedule[key] = json.loads((CONFIGS / schedule[key]).read_text())
        if not independent:
            repeats = schedule.pop("transfer_repeats")
            if algorithm != "ppo":
                schedule["blocks"] = [dict(schedule["blocks"][-1], repeat=repeats)]
    validate_schedule(schedule["flat_schedule"])
    return sum(b["repeat"] * len(b["scenes"]) for b in schedule["blocks"])
