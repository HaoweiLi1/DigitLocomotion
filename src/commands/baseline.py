"""Evaluate original walking controllers using the same physical metrics as frozen RL."""

import argparse
import json
from pathlib import Path

from src.experiments import command_plan, variation_fields, write_json
from src.learning.baselines import make_baseline, baseline_policy
from src.learning.rollout import run_episode
from src.paths import CONFIGS, ROOT
from src.provenance import capture_provenance
from src.simulation.terrain import read_terrain
from src.walking import extension as extension_object


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src baseline", description=__doc__)
    parser.add_argument("--controller", type=Path, help="File exporting controller(state, command)")
    parser.add_argument("--planner", type=Path, help="File exporting Gait.reset and Gait.update")
    parser.add_argument("--reference", choices=[
        "alip", "fourier", "alip-straight", "fourier-straight", "pdpi", "mpc", "custom",
    ], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--action-repeat", type=int, default=40)
    parser.add_argument("--desired-velocity", type=float, nargs=2, default=[1.0, 0.0])
    parser.add_argument("--initial-velocity-noise", type=float, default=.02)
    parser.add_argument("--control-config", type=Path)
    parser.add_argument("--terrain-config", type=Path, help="Scheduled collision terrain JSON")
    parser.add_argument("--path-feedback", type=Path)
    parser.add_argument("--tracking-config", type=Path)
    parser.add_argument("--feedback-config", type=Path,
                        help="Hand-designed PDPI/MPC heading and speed gains")
    parser.add_argument("--command-plan", nargs="+", metavar="TIME:SPEED",
                        help="Retarget a scheduled forward command (m/s) at simulation times (s)")
    parser.add_argument("--model-variation", nargs="+", metavar="KEY=VALUE",
                        help="Simulated mass_scale, payload_kg or ground friction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.episodes <= 0 or args.output.exists():
        parser.error("Use a positive episode count and a new output directory")
    if (args.reference == "custom") != bool(args.planner):
        parser.error("Use --reference custom with --planner FILE")
    if args.planner and args.command_plan:
        parser.error("Custom planners take a constant velocity command")
    if args.controller and args.reference not in (
        "alip-straight", "fourier-straight", "pdpi", "mpc"
    ):
        parser.error("--controller requires a straight, pdpi or mpc baseline")
    task = {k: v for k, v in vars(args).items()
            if k not in ("episodes", "output", "controller", "planner")}
    try:
        for key, parse in (("command_plan", command_plan), ("model_variation", variation_fields)):
            entries = task.pop(key)
            if entries is not None:
                task[key] = parse(entries)
    except ValueError as exc:
        parser.error(str(exc))
    feedback = task.pop("feedback_config")
    if feedback is not None:
        if args.reference not in ("pdpi", "mpc"):
            parser.error("Feedback configuration requires pdpi or mpc")
        task["feedback_config"] = json.loads(feedback.read_text())
    tracking = task.pop("tracking_config")
    if tracking is not None:
        if not args.reference.endswith("-straight"):
            parser.error("Tracking configuration requires an explicit straight controller")
        task["tracking_config"] = json.loads(tracking.read_text())
    for key in ("control_config", "path_feedback"):
        value = task.pop(key)
        if value is not None:
            if args.reference not in ("pdpi", "mpc") and not (
                key == "control_config" and (args.planner or args.reference.endswith("-straight"))
            ):
                parser.error("Original baselines retain their original controller settings")
            task[key] = json.loads(value.read_text())
    terrain = task.pop("terrain_config")
    if terrain:
        if not args.planner and "speed_schedule" not in (task.get("control_config") or {}):
            parser.error("Terrain requires a scheduled baseline")
        task["terrain_config"] = read_terrain(terrain)
    extension = args.planner or args.controller
    custom = {}
    factory = None
    if extension:
        if not extension.is_file():
            parser.error(f"Expected a Python file at {extension}")
        factory = extension_object(extension, planner=bool(args.planner))
        custom["planner" if args.planner else "controller"] = str(extension)
    if args.planner:
        from src.learning.env import LocomotionEnv

        if not isinstance(factory, type):
            parser.error("Use run --method alip-mpc --planner FILE for plan(step)")
        env = LocomotionEnv(**task, planner=factory(), task_mode="velocity",
                            reward_version="filtered-v2")
    else:
        env = make_baseline(**task)
    env.custom_feedback = args.controller is not None
    task.update(custom)
    args.output.mkdir(parents=True)
    write_json(args.output / "config.json", dict(**task, episodes=args.episodes))
    write_json(args.output / "effective_config.json", {**env.effective_configuration(), **custom})
    inputs = [
        *env.physics.terrain.input_files(terrain),
        env.physics.model_path, Path(env.physics.default_qpos_source),
        CONFIGS / "walking_pd.json", CONFIGS / "fourier.json",
        *sorted((ROOT / "src/native").glob("*.so")),
    ]
    if args.reference.endswith("-straight"):
        inputs.append(tracking or CONFIGS / "feedback.json")
    inputs.extend(path for path in (args.control_config, args.path_feedback, feedback, extension)
                  if path is not None)
    write_json(args.output / "provenance.json", capture_provenance(inputs))
    report = dict(status="running", mode="evaluation", real_gradient_updates=0,
                  actor_parameters_changed=False, episodes=[], task=task)
    try:
        for _ in range(args.episodes):
            policy = baseline_policy(env, factory if args.controller else None)
            report["episodes"].append(run_episode(env, policy))
            write_json(args.output / "report.json", report)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(args.output / "report.json", report)
    return 0
