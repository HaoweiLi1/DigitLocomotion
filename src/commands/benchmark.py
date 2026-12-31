"""Compare frozen policies and zero residual with matched tasks and evaluation seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys

import torch

from src.experiments import read_scenario, run_job, write_json
from src.learning.baselines import original_controller_settings
from src.learning.curriculum import block_task, scenario_task
from src.learning.evaluation import (
    comparison_task,
    require_test_seeds,
    summarize_episodes,
)
from src.paths import DATA, MODELS, ROOT, checkpoint_path
from src.provenance import capture_provenance


def _summary(jobs: list[dict], episodes: int) -> tuple[dict, list[str]]:
    policies, failures = {}, []
    for job in jobs:
        path = Path(job["output"]) / "report.json"
        if job["exit_code"] != 0 or not path.exists():
            failures.append(f"{job['label']}/seed{job['seed']}: evaluation command failed")
            continue
        report = json.loads(path.read_text())
        if (
            report["status"] != "complete"
            or report["mode"] != "evaluation"
            or report["real_gradient_updates"] != 0
            or report["actor_parameters_changed"]
            or len(report["episodes"]) != episodes
        ):
            failures.append(
                f"{job['label']}/seed{job['seed']}: incomplete or non-frozen evaluation"
            )
            continue
        policy = policies.setdefault(job["label"], dict(episodes=[], by_seed={}))
        policy["episodes"].extend(report["episodes"])
        policy["by_seed"][str(job["seed"])] = summarize_episodes(report["episodes"])
    return {
        label: dict(aggregate=summarize_episodes(data["episodes"]), by_seed=data["by_seed"])
        for label, data in policies.items()
    }, failures


def _variation_arguments(variation: dict) -> list[str]:
    """Return the evaluation option for a model variation; unset fields keep the model value."""
    entries = [f"{key}={value}" for key, value in variation.items() if value is not None]
    return ["--model-variation", *entries] if entries else []


def _layout_seeds(course: dict) -> set[int]:
    """Return the seeds that draw a course's random sections; ramps, stairs and files have none."""
    parts = course["parts"] if course.get("kind") == "mixed" else [course]
    return {part.get("seed", 0) for part in parts
            if part.get("kind") in ("bars", "rough", "field", "wave", "blocks")}


def _used_courses(checkpoint: dict) -> tuple[list[dict], list[str]]:
    """List the training and validation courses of a policy and of its initialization sources.

    Block schedules count every planned episode, since weights do not save where they stopped.
    """
    courses, unchecked = [], []
    while checkpoint:
        task = checkpoint["config"]["task"]
        protocol = {**checkpoint.get("training_state", {}).get("context", {}),
                    **checkpoint.get("training_protocol", {})}
        schedule = protocol.get("training_schedule") or []
        used = [task, *(protocol.get("validation_scenarios") or [])]
        if isinstance(schedule, dict):
            scenes = [scene for block in schedule["blocks"]
                      for scene in block["scenes"] * block["repeat"]]
            # A course depends only on the number of earlier episodes, not on their records.
            used += [block_task(task, schedule, [None] * i)[0]
                     for i, scene in enumerate(scenes) if scene not in ("flat", "push")]
        else:
            used += [scenario for stage in schedule for scenario in stage["scenarios"]]
        courses += [s["terrain_config"] for s in used if s.get("terrain_config")]
        source = (protocol.get("initialization") or {}).get("source")
        checkpoint = None
        if source:
            path = checkpoint_path(source["path"])
            if path.is_file():
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            else:
                unchecked.append(source["path"])
                print(f"Courses used by initialization source {source['path']} are unchecked: "
                      "file missing", file=sys.stderr)
    return courses, unchecked


def _write_markdown(output: Path, summary: dict) -> None:
    lines = [
        "# Frozen-policy comparison",
        "",
        f"Evaluation status: **{summary['status']}**. Seeds: {summary['seeds']}.",
        f"Terrain overlap check: **{summary['terrain_check']['status']}**.",
        "Full-duration counts include every valid episode, including physical/task failures.",
        "",
        "| Policy | Full duration | Goals | Mean speed (m/s) | Cycle RMSE x (m/s) |"
        " Max lateral (m) | Action bounds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, policy in sorted(summary["policies"].items()):
        row = policy["aggregate"]
        cycles = row["mean_cycle_velocity_rmse"]
        error = f"{cycles[0]:.6f}" if cycles is not None else "unmeasured"
        lines.append(
            f"| {label} | {row['full_duration_count']}/{row['episodes']} | {row['goal_count']} |"
            f" {row['mean_forward_speed']:.6f} | {error} | {row['max_lateral_offset']:.6f} |"
            f" {row['mean_action_bound_fraction']:.2%} |"
        )
    lines += [
        "",
        "Cycle errors use episodes with measured complete cycles; per-policy counts and",
        "per-seed metrics are in [summary.json](summary.json). Evaluation seeds characterize",
        "initial-state variation; algorithm comparisons additionally require independent training",
        "seeds.",
        "[Plan](plan.json) records the shared task and exact commands;",
        "[provenance](provenance.json) records source, runtime and input identities.",
    ]
    if summary["terrain_check"]["unchecked_sources"]:
        lines += ["", "Unchecked initialization sources. Held-out terrain is unverified.", ""]
        lines.extend(f"- `{p}`" for p in summary["terrain_check"]["unchecked_sources"])
    if summary["failures"]:
        lines += ["", "Incomplete evaluation jobs:", "", *[f"- {x}" for x in summary["failures"]]]
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m src benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Compare checkpoints across seeds, or score one walk.\n"
                    "  python -m src benchmark --method alip-mpc --surface rough-a\n"
                    "  python -m src benchmark --planner scripts/examples/gait.py --compare alip-mpc\n"
                    "  python -m src benchmark --method alip-mpc --help",
    )
    parser.add_argument(
        "--checkpoint", nargs=2, action="append", required=True, metavar=("NAME", "PATH")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 37])
    parser.add_argument("--baseline", nargs=2, action="append", default=[],
                        metavar=("NAME", "REFERENCE"),
                        help="Original alip/fourier or hand-designed pdpi/mpc controller under speed-v1 evaluation gates")
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per policy per seed")
    parser.add_argument("--max-steps", type=int, help="Explicit duration override for every policy")
    parser.add_argument("--scenario", type=Path, metavar="FILE_OR_NAME",
                        help="Scenario JSON or a named low-speed case for compatible checkpoints")
    parser.add_argument(
        "--workers", type=int, default=1, help="Independent CPU evaluation processes"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.episodes <= 0 or args.workers <= 0 or any(seed < 0 for seed in args.seeds):
        parser.error("Positive episode/worker counts and nonnegative seeds required")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Evaluation seeds must be unique")
    labels = [name for name, _ in args.checkpoint + args.baseline]
    if len(set(labels)) != len(labels) or "reference" in labels:
        parser.error("Policy names must be unique; 'reference' is reserved for zero residual")
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) for name in labels):
        parser.error("Use policy names with letters, digits, underscores or hyphens")
    if args.output.exists():
        parser.error("Use a new output directory")
    paths = [Path(path).resolve() for _, path in args.checkpoint]
    try:
        saved = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        task = comparison_task(saved, args.max_steps)
        require_test_seeds(saved, args.seeds)
        scenario_name = None
        scenario = {}
        if args.scenario:
            scenario, args.scenario, scenario_name = read_scenario(args.scenario)
            if scenario_name and task["reward_version"] != "terrain-v4":
                if scenario["terrain_config"]["kind"] != "flat":
                    parser.error(f"{scenario_name} needs a terrain-v4 checkpoint")
                if "speed_schedule" in (task.get("control_config") or {}):
                    parser.error(f"{scenario_name} needs a low-speed checkpoint")
                # Flat policies already use the plane and take a speed only.
                scenario = {"desired_velocity": scenario["desired_velocity"]}
        task = scenario_task(task, scenario)
        baselines = {label: original_controller_settings(reference, task)
                     for label, reference in args.baseline}
        terrain = task.get("terrain_config", {})
        terrain_check = dict(status="not_applicable", unchecked_sources=[])
        if terrain.get("kind", "flat") != "flat":
            seeds = _layout_seeds(terrain)
            for checkpoint in saved:
                courses, missing = _used_courses(checkpoint)
                terrain_check["unchecked_sources"].extend(missing)
                if any(c == terrain or seeds & _layout_seeds(c) for c in courses):
                    raise ValueError("Test terrain seeds must differ from training and validation")
            terrain_check["status"] = (
                "incomplete" if terrain_check["unchecked_sources"] else "passed"
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = args.output.resolve()
    output.mkdir(parents=True)
    artifacts = [
        *paths,
        *sorted((MODELS / "digit").glob("*.xml")),
        *sorted((MODELS / "digit").glob("*.urdf")),
        *sorted((DATA / "initial_states").glob("*.txt")),
        *sorted((ROOT / "src/native").glob("*.so")),
    ]
    if args.scenario:
        artifacts.append(args.scenario)
        if terrain.get("kind") == "heightfield":
            artifacts.append(Path(terrain["file"]))
    write_json(output / "provenance.json", capture_provenance(artifacts))
    jobs = []
    options = {"reference": ["--checkpoint", str(paths[0]), "--zero-action"]}
    options.update(
        {label: ["--checkpoint", str(path)] for (label, _), path in zip(args.checkpoint, paths)}
    )
    scenario_arguments = []
    if "terrain_config" in scenario:
        terrain_path = output / "terrain.json"
        write_json(terrain_path, scenario["terrain_config"])
        scenario_arguments += ["--terrain-config", str(terrain_path)]
    if "desired_velocity" in scenario:
        scenario_arguments += ["--desired-velocity", *map(str, scenario["desired_velocity"])]
    if "initial_velocity_noise" in scenario:
        scenario_arguments += ["--initial-velocity-noise", str(scenario["initial_velocity_noise"])]
    if "model_variation" in scenario:
        scenario_arguments += _variation_arguments(scenario["model_variation"])
    for label, settings in baselines.items():
        arguments = []
        for key, value in settings.items():
            if key == "model_variation":
                arguments += _variation_arguments(value)
                continue
            if isinstance(value, dict):
                settings_path = output / f"{label}-{key}.json"
                write_json(settings_path, value)
                value = str(settings_path)
            arguments += ["--" + key.replace("_", "-")]
            arguments += list(map(str, value)) if isinstance(value, list) else [str(value)]
        options[label] = arguments
    for label, arguments in options.items():
        for seed in args.seeds:
            destination = output / f"{label}-seed{seed}"
            command = [
                sys.executable,
                "-m",
                "src",
                "baseline" if label in baselines else "evaluate",
                *arguments,
                *(scenario_arguments if label not in baselines else []),
                "--seed",
                str(seed),
                "--episodes",
                str(args.episodes),
                "--output",
                str(destination),
            ]
            if args.max_steps is not None:
                command += ["--max-steps", str(args.max_steps)]
            jobs.append(
                dict(
                    label=label,
                    seed=seed,
                    command=command,
                    output=str(destination),
                    log=str(output / f"{label}-seed{seed}.log"),
                )
            )
    write_json(
        output / "plan.json",
        dict(
            task=task,
            scenario_name=scenario_name, scenario_overrides=scenario,
            terrain_check=terrain_check,
            original_controllers=baselines,
            seeds=args.seeds,
            episodes=args.episodes,
            workers=args.workers,
            jobs=jobs,
        ),
    )
    finished = []
    write_json(output / "summary.json", dict(status="running", jobs=[]))
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, job, ROOT) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                finished.append(result)
                write_json(output / "jobs.json", finished)
                print(
                    f"{result['label']} seed={result['seed']} exit={result['exit_code']}",
                    flush=True,
                )
        policies, failures = _summary(finished, args.episodes)
        summary = dict(
            status="failed" if failures else "complete",
            terrain_check=terrain_check,
            task=task,
            original_controllers=baselines,
            seeds=args.seeds,
            episodes_per_seed=args.episodes,
            policies=policies,
            failures=failures,
        )
        write_json(output / "summary.json", summary)
        _write_markdown(output, summary)
    except BaseException as exc:
        write_json(
            output / "summary.json",
            dict(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=str(exc),
                jobs=finished,
            ),
        )
        raise
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
