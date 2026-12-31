"""Walk with a built-in method, a feedback controller or a Python gait planner."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time

from src.experiments import command_plan, read_scenario, write_json
from src.paths import CONFIGS, ROOT
from src.provenance import capture_provenance
from src.walking import (
    CONTROLLERS, METHODS, PRESETS, check_walker, extension, make_walker, method_config,
)


def walking_options(parser: argparse.ArgumentParser) -> None:
    """Share controller selection across walking and push tests."""
    parser.add_argument("--method", choices=METHODS, help="Built-in method (default: alip-fb)")
    parser.add_argument("--planner", type=Path,
                        help="Python plan(step) for alip-mpc or standalone Gait class")
    parser.add_argument("--controller", type=Path, help="Python feedback on a model-based gait")
    parser.add_argument("--preset", choices=PRESETS, default="published",
                        help="Published settings, uneven-ground tuning or training demo")
    parser.add_argument("--control-config", type=Path,
                        help="Replace the primary method's entire control object with JSON")
    parser.add_argument("--rl-off", action="store_true", help="Disable the policy corrections")
    parser.add_argument("--speed", type=float, default=1., help="Forward speed in m/s")
    parser.add_argument("--output", type=Path, help="New folder (default: timestamp under outputs)")


def selection(parser, args) -> tuple[str, dict, list, object]:
    """Resolve the primary walker and its input paths."""
    if args.output is None:
        args.output = ROOT / "outputs" / datetime.now().strftime("walk-%Y%m%d-%H%M%S-%f")
    if args.output.exists():
        parser.error("Choose a new output directory")
    files = [p for p in (args.planner, args.controller, args.control_config) if p]
    for path in files:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    planner = extension(args.planner, planner=True) if args.planner else None
    standalone = isinstance(planner, type)
    if not math.isfinite(args.speed) or (not standalone and not 1 <= args.speed <= 3):
        parser.error("Use a finite speed, from 1 to 3 m/s for built-in methods")
    method = args.method or ("alip-mpc" if planner else "alip-fb")
    spec = {} if standalone and not args.method else method_config(method, args.preset)
    if standalone and args.preset != "published" and not getattr(args, "compare", None):
        parser.error("--preset only applies to named methods")
    paths = [] if standalone else [CONTROLLERS / f"{method}.json"]
    if args.control_config:
        spec["control"] = json.loads(args.control_config.read_text())
    check_walker(spec, controller=args.controller, planner=planner, rl_off=args.rl_off)
    if "checkpoint" in spec:
        paths.append(ROOT / spec["checkpoint"])
        if args.preset == "demo" and not args.control_config:
            paths.append(CONFIGS / "training/policy-schedule.json")
    paths.extend(files)
    label = args.planner.stem if standalone else method
    if planner and not standalone:
        label += " + " + args.planner.stem
    if args.controller:
        label += " + " + args.controller.stem
    if args.control_config:
        label += f" [{args.control_config.stem}]"
    if args.rl_off:
        label += " (RL off)"
    return label, spec, paths, planner


def view_episode(env, policy) -> dict:
    """Follow a single walker at wall-clock speed."""
    import mujoco.viewer
    from src.learning.rollout import run_episode

    with mujoco.viewer.launch_passive(env.physics.m, env.physics.d) as viewer:
        start = time.monotonic()

        def sync():
            """Keep the pelvis in view."""
            if not viewer.is_running():
                raise InterruptedError("Viewer closed")
            with viewer.lock():
                viewer.cam.lookat[:] = env.physics.d.qpos[:3]
            viewer.sync()
            elapsed = env.physics_steps * env.physics.m.opt.timestep
            time.sleep(max(0., start + elapsed - time.monotonic()))

        return run_episode(env, policy, on_step=sync)


def print_results(names, episodes) -> None:
    """Print the same physical measurements for a walk or a video."""
    print(f"{'Method':24} {'Time (s)':>9} {'Mean m/s':>10} {'Peak yaw (rad)':>15}  Stop")
    for name, episode in zip(names, episodes):
        print(f"{name:24} {episode['duration_seconds']:9.2f} "
              f"{episode['mean_forward_speed']:10.3f} "
              f"{episode['max_physics_heading_rad']:15.4f}  {episode['termination_reason']}")


def main(argv=None, mode="run") -> int:
    """Run one matched trial per selected method and print physical metrics."""
    parser = argparse.ArgumentParser(prog=f"python -m src {mode}", description=__doc__)
    walking_options(parser)
    parser.add_argument("--compare", nargs="+", choices=METHODS, help="Additional methods")
    parser.add_argument("--command-plan", nargs="+", metavar="TIME:SPEED",
                        help="Retarget built-in gaits at times in seconds, e.g. 6:3 36:1")
    parser.add_argument("--seconds", type=float, help="Duration including startup (default 66 s)")
    parser.add_argument("--seed", type=int, help="Start seed (default 42 or first surface start)")
    parser.set_defaults(surface=None)
    if mode == "benchmark":
        parser.add_argument("--surface", help="Score one published course, rough-a to rough-f")
        parser.add_argument("--scenario", type=Path,
                            help="Scenario JSON (built-in methods require 1–3 m/s)")
    parser.add_argument("--terrain-config", type=Path, help="Course JSON (default: flat)")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--video", action="store_true", help="Save comparison.mp4")
    display.add_argument("--view", action="store_true", help="Open the MuJoCo viewer")
    args = parser.parse_args(argv)
    scenario, path = {}, None
    try:
        if mode == "benchmark" and args.scenario:
            if args.terrain_config or args.command_plan:
                parser.error("Use the scenario alone to set terrain and speed")
            scenario, path, _ = read_scenario(args.scenario)
            if "desired_velocity" in scenario:
                if scenario["desired_velocity"][1] != 0:
                    parser.error("Walking comparisons require a forward command")
                args.speed = scenario["desired_velocity"][0]
        if args.surface is not None:
            from src.commands.traversal import PROFILES, SURFACES, surface_task

            if (args.scenario or args.terrain_config or args.command_plan or args.video
                    or args.view or args.speed != 1 or args.seconds is not None):
                parser.error("--surface sets a 35 s course at 1 m/s without video or a viewer")
            task = surface_task(args.surface, args.seed)
        label, spec, inputs, planner = selection(parser, args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.view and (args.compare or mode == "replay"):
        parser.error("--view displays one walker in run mode")
    if args.surface is not None:
        inputs.extend([SURFACES, PROFILES])
    else:
        seconds = 66. if args.seconds is None else args.seconds
        if not math.isfinite(seconds) or seconds < .02:
            parser.error("Use at least 0.02 seconds")
        task = dict(desired_velocity=[args.speed, 0.], seed=42 if args.seed is None else args.seed,
                    action_repeat=40, initial_velocity_noise=.02, max_steps=round(50 * seconds))
    if path:
        from src.learning.curriculum import scenario_task

        inputs.append(path)
        task = scenario_task(task, scenario)
    if args.command_plan:
        if isinstance(planner, type):
            parser.error("Standalone gaits take a constant velocity command")
        try:
            task["command_plan"] = command_plan(args.command_plan)
        except ValueError as exc:
            parser.error(str(exc))
    if args.terrain_config:
        from src.simulation.terrain import read_terrain

        task["terrain_config"] = read_terrain(args.terrain_config)
    import torch

    with torch.inference_mode():
        try:
            primary = make_walker(spec, task, controller=args.controller,
                                  planner=planner, rl_off=args.rl_off)
        except ValueError as exc:
            parser.error(str(exc))
        return simulate(parser, args, mode, {label: primary}, inputs, task)


def simulate(parser, args, mode, walkers, inputs, task) -> int:
    """Run the primary walker and any comparisons for numerical, live or recorded output."""
    from src.learning.rollout import run_episode

    for name in args.compare or []:
        if name in walkers:
            parser.error(f"Repeated method: {name}")
        try:
            other = method_config(name, args.preset)
            walkers[name] = make_walker(other, task)
        except ValueError as exc:
            parser.error(str(exc))
        inputs.append(CONTROLLERS / f"{name}.json")
        if "checkpoint" in other:
            inputs.append(ROOT / other["checkpoint"])
            if args.preset == "demo":
                inputs.append(CONFIGS / "training/policy-schedule.json")
    inputs.extend([CONFIGS / "walking_pd.json", CONFIGS / "fourier.json",
                   *sorted((ROOT / "src/native").glob("*.so"))])
    for env, _ in walkers.values():
        inputs.extend([env.physics.model_path, Path(env.physics.default_qpos_source),
                       *env.physics.terrain.input_files(args.terrain_config)])
    print(f"Output: {args.output}")
    config = dict(task, methods=list(walkers), preset=args.preset)
    if args.surface is not None:
        from src.commands.traversal import run_surface

        config["surface"] = args.surface
    if mode == "replay" or args.video:
        from src.commands.replay import record

        envs, actors = zip(*walkers.values())
        entries = [dict(label=name) for name in walkers]
        episodes = record(args.output, task, envs, actors, entries, inputs)
        write_json(args.output / "config.json", config)
        print_results(walkers, episodes)
        return 0
    args.output.mkdir(parents=True)
    write_json(args.output / "provenance.json", capture_provenance(inputs))
    write_json(args.output / "config.json", config)
    settings = {name: env.effective_configuration() for name, (env, _) in walkers.items()}
    write_json(args.output / "effective_config.json",
               settings if len(settings) > 1 else next(iter(settings.values())))
    report = dict(status="running", mode="evaluation", real_gradient_updates=0,
                  actor_parameters_changed=False, episodes=[], task=task, methods=list(walkers))
    runner = view_episode if args.view else run_episode
    if args.surface is not None:
        report["surface"] = args.surface
        runner = run_surface
    try:
        for env, policy in walkers.values():
            report["episodes"].append(runner(env, policy))
        report["status"] = "complete"
        print_results(walkers, report["episodes"])
        if args.surface is not None:
            for name, episode in zip(walkers, report["episodes"]):
                course = episode["course"]
                print(f"{name}: traversal={course['traversal']} "
                      f"contact_checked_pass={course['contact_checked_pass']} "
                      f"failures={course['failures']}")
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(args.output / "report.json", report)
    return 0
