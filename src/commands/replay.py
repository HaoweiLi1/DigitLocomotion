"""Record matched frozen policies side by side at real-time simulation playback speed."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.experiments import write_json
from src.learning.baselines import (
    make_baseline, baseline_policy, original_controller_settings, policy_env,
)
from src.learning.env import LocomotionEnv
from src.learning.evaluation import comparison_task
from src.learning.policies import load_frozen_policy
from src.learning.rollout import EpisodeMetrics
from src.provenance import capture_provenance, file_identity
from src.simulation.terrain import read_terrain


def _advance_passive(env: LocomotionEnv, target_time_s: float) -> None:
    """Advance zero-actuator physics for video only, leaving episode metrics untouched."""
    physics = env.physics
    while physics.d.time + physics.m.opt.timestep / 2 < target_time_s:
        physics.step_passive()


class VideoTail:
    """Continue a failed panel outside the scored episode on its original decision clock."""

    def __init__(self, env: LocomotionEnv, actor, state, action, passive: bool) -> None:
        """Latch the first stop and retain the action interrupted by a corridor crossing."""
        self.env, self.actor = env, actor
        self.state, self.action = state, action
        self.reason = env.last_info["termination_reason"]
        self.time = float(env.physics.d.time)
        self.active = not passive and env.resume_for_video()
        self.stop = None if self.active else ("requested_passive" if passive else self.reason)

    def advance(self, target_s: float) -> dict:
        """Hold a partial action, then replan until a physical stop requires free motion."""
        env = self.env
        data = env.physics.d
        half_tick = env.physics.m.opt.timestep / 2
        if self.active and data.time + half_tick < target_s:
            if env.physics_steps % env.action_repeat == 0:
                self.action = self.actor(self.state)
            self.state, _, done = env.step(self.action)
            if done and not env.truncated:
                self.active = False
                self.stop = env.last_info["termination_reason"]
        if not self.active:
            _advance_passive(env, target_s)
        if abs(data.time - target_s) > half_tick:
            raise RuntimeError("Video is off the simulation clock")
        return dict(time_s=float(data.time), base_position_m=data.qpos[:3].tolist(),
                    velocity_world_m_s=data.qvel[:2].tolist(), control_stop=self.stop,
                    mode="controlled" if self.active else "passive")


def main(argv=None):
    """Render synchronous panels and preserve the first scored stop for each controller."""
    parser = argparse.ArgumentParser(
        prog="python -m src replay", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Record checkpoint panels or a single walking comparison.\n"
                    "  python -m src replay --method alip-mpc --compare td3\n"
                    "  python -m src replay --method alip-mpc --help\n"
                    "Check a recorded crossing with python -m scripts.replay td3 --surface rough-a",
    )
    parser.add_argument("--checkpoint", nargs=2, action="append", default=[],
                        metavar=("LABEL", "PATH"))
    parser.add_argument("--baseline", nargs=2, action="append", default=[],
                        metavar=("LABEL", "REFERENCE"), help="Original alip/fourier or hand-designed pdpi/mpc controller")
    parser.add_argument("--baseline-config", nargs=2, action="append", default=[],
                        metavar=("LABEL", "JSON"),
                        help="Explicit controller/feedback settings for a named baseline panel")
    parser.add_argument("--policy-control-config", type=Path,
                        help="Explicit controller override for frozen policies; weights stay fixed")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--desired-velocity", type=float, nargs=2,
                        help="Explicit shared world-frame velocity override in m/s")
    parser.add_argument("--initial-velocity-noise", type=float,
                        help="Explicit shared reset velocity standard deviation in m/s")
    parser.add_argument("--continue-after-failure", action="store_true",
                        help="Force passive playback even after a heading or lateral crossing")
    parser.add_argument("--terrain-config", type=Path,
                        help="Terrain JSON for all panels (grid paths relative to JSON)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= len(args.checkpoint) + len(args.baseline) <= 9 or args.max_steps < 2:
        parser.error("Use one to nine panels and a horizon of at least two decisions")
    if args.output.exists():
        parser.error("Output directory exists; use a new path")
    baseline_configs = {}
    for label, path in args.baseline_config:
        if label not in dict(args.baseline) or label in baseline_configs:
            parser.error("Each baseline configuration must identify one distinct baseline label")
        config = json.loads(Path(path).read_text())
        if not isinstance(config, dict) or config.keys() - {
            "control_config", "tracking_config", "feedback_config", "path_feedback",
        }:
            parser.error("Baseline configurations may only override controller and feedback settings")
        baseline_configs[label] = config
    policies = [load_frozen_policy(Path(path)) for _, path in args.checkpoint]
    tasks = [dict(p.task) for p in policies]
    if args.initial_velocity_noise is not None:
        if not np.isfinite(args.initial_velocity_noise) or args.initial_velocity_noise < 0:
            parser.error("Initial velocity noise must be finite and nonnegative")
        for task in tasks:
            task["initial_velocity_noise"] = args.initial_velocity_noise
    policy_control = (json.loads(args.policy_control_config.read_text())
                      if args.policy_control_config is not None else None)
    if policy_control is not None:
        if not policies:
            parser.error("Policy controller override requires a checkpoint panel")
        for policy_task in tasks:
            policy_task["control_config"] = policy_control
    task = (comparison_task([dict(config=dict(task=t)) for t in tasks], args.max_steps)
            if policies else dict(reward_version="speed-v1", max_steps=args.max_steps,
                                  action_repeat=40, desired_velocity=[1.0, 0.0],
                                  initial_velocity_noise=.02))
    if args.initial_velocity_noise is not None:
        task["initial_velocity_noise"] = args.initial_velocity_noise
    if args.desired_velocity is not None:
        task["desired_velocity"] = args.desired_velocity
    task["seed"] = args.seed
    terrain = (dict(terrain_config=read_terrain(args.terrain_config))
               if args.terrain_config else {})
    envs = [make_baseline(**{
        **original_controller_settings(reference, task),
        **baseline_configs.get(label, {}), **terrain,
    }, seed=args.seed) for label, reference in args.baseline]
    task.update(terrain)
    envs += [policy_env(**task) for _ in policies]
    actors = ([baseline_policy(env) for env in envs[:len(args.baseline)]]
              + [lambda state, p=p: p.agent.choose_action(state, 0, turn_off_noise=True)
                 for p in policies])
    entries = ([dict(label=label, baseline=reference) for label, reference in args.baseline]
               + [dict(label=label, checkpoint=file_identity(Path(path)))
                  for label, path in args.checkpoint])
    inputs = [Path(path) for _, path in args.checkpoint + args.baseline_config]
    if args.policy_control_config:
        inputs.append(args.policy_control_config)
    inputs.extend(envs[0].physics.terrain.input_files(args.terrain_config))
    record(args.output, task, envs, actors, entries, inputs, args.continue_after_failure,
           args.desired_velocity, args.initial_velocity_noise, policy_control)
    return 0


def record(output, task, envs, actors, entries, inputs, continue_after_failure=False,
           desired_velocity=None, initial_velocity_noise=None, policy_control=None) -> list[dict]:
    """Render walkers on the same simulation clock and save per-panel results."""
    if not shutil.which("ffmpeg"):
        raise FileNotFoundError("Video recording requires ffmpeg. See install/README.md")
    max_steps = task["max_steps"]
    states = [env.reset() for env in envs]
    metrics = [EpisodeMetrics(env.desired_velocity, env.action_limit, env.max_steps) for env in envs]
    traces = [[] for _ in envs]
    post_failure = [[] for _ in envs]
    start_times = [float(env.physics.d.time) for env in envs]
    episodes = [None] * len(envs)
    tails = [None] * len(envs)
    views = [mujoco.MjData(env.physics.m) for env in envs]
    width, height, stride = 640, 480, min(2, max_steps)
    columns = min(3, len(envs))
    rows = (len(envs) + columns - 1) // columns
    fps = 1 / (envs[0].control_dt * stride)
    output.mkdir(parents=True)
    font = ImageFont.load_default(size=18)
    frames = 0
    with ExitStack() as stack:
        renderers, cameras = [], []
        for env in envs:
            model = env.physics.m
            model.vis.headlight.ambient[:] = .5
            model.vis.headlight.diffuse[:] = .7
            renderer = mujoco.Renderer(model, height=height, width=width)
            # MuJoCo 2.3.7 exposes the two owned contexts rather than Renderer.close().
            stack.callback(renderer._gl_context.free)
            stack.callback(renderer._mjr_context.free)
            renderers.append(renderer)
            camera = mujoco.MjvCamera()
            camera.distance, camera.azimuth, camera.elevation = 3.5, 125, -15
            cameras.append(camera)
        encoder = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width * columns}x{height * rows}",
            "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
            "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output / "comparison.mp4"),
        ], stdin=subprocess.PIPE)
        try:
            for step in range(max_steps):
                for i, (env, actor) in enumerate(zip(envs, actors)):
                    if episodes[i] is None:
                        action = actor(states[i])
                        states[i], reward, done = env.step(action)
                        metrics[i].add(action, reward, env.last_info)
                        traces[i].append(dict(
                            time_s=float(env.physics.d.time),
                            velocity_world_m_s=env.physics.d.qvel[:2].tolist(),
                            filtered_velocity_m_s=env.filtered_velocity.tolist(),
                            cycle_velocity_m_s=env.cycle_velocity.tolist(),
                            cycle_count=env.cycle_count,
                            lateral_offset_m=env.last_info["lateral_offset"],
                            heading_rad=env.last_info["heading_error"],
                        ))
                        if done:
                            episodes[i] = deepcopy(metrics[i].finish(env.last_info))
                            if not env.truncated:
                                tails[i] = VideoTail(env, actor, states[i], action,
                                                     continue_after_failure)
                    if tails[i]:
                        target = start_times[i] + (step + 1) * env.control_dt
                        post_failure[i].append(tails[i].advance(target))
                if (step + 1) % stride != 0:
                    continue
                panels = []
                for i, env in enumerate(envs):
                    data = env.physics.d
                    cameras[i].lookat[:] = data.qpos[:3] + np.array([.28, 0, -.05])
                    if not tails[i]:
                        cameras[i].lookat[1] = env.initial_xyz[1]
                    views[i].qpos[:] = data.qpos
                    views[i].time = data.time
                    mujoco.mj_fwdPosition(env.physics.m, views[i])
                    renderers[i].update_scene(views[i], camera=cameras[i])
                    panel = Image.fromarray(renderers[i].render())
                    draw = ImageDraw.Draw(panel)
                    draw.rectangle((0, 0, width, 107), fill=(18, 26, 40))
                    draw.text((12, 7), entries[i]["label"], font=font, fill="white")
                    draw.text((12, 32), f"Command {env.desired_velocity[0]:.2f} m/s | "
                              f"Sim {data.time:.2f} s | 1x playback", font=font, fill="white")
                    tail = tails[i]
                    if tail:
                        mode = "Planning active" if tail.active else "Zero actuator torque"
                        detail = f"FAILED at {tail.time:.4f} s | {tail.reason} | Unscored"
                        motion = f"{mode} | vx {data.qvel[0]:.3f} m/s"
                        if tail.stop and tail.stop != tail.reason:
                            motion += f" | {tail.stop}"
                        draw.text((12, 82), motion,
                                  font=font, fill=(255, 202, 117))
                    else:
                        detail = (f"Actual vx {data.qvel[0]:.3f} m/s | "
                                  f"Filtered {env.filtered_velocity[0]:.3f} m/s")
                        heading = (f"Heading error "
                                  f"Yaw {np.degrees(env.last_info['heading_error']):+.1f} deg | "
                                  f"Lateral {100 * env.last_info['lateral_offset']:+.1f} cm")
                        draw.text((12, 82), heading, font=font, fill=(164, 211, 249))
                    draw.text((12, 57), detail, font=font,
                              fill=(255, 148, 130) if tail else (164, 211, 249))
                    panels.append(np.asarray(panel))
                panels += [np.zeros_like(panels[0])] * (rows * columns - len(panels))
                frame = np.concatenate([
                    np.concatenate(panels[start:start + columns], axis=1)
                    for start in range(0, len(panels), columns)
                ], axis=0)
                encoder.stdin.write(frame.tobytes())
                frames += 1
                if step + 1 == min(500, max_steps - max_steps % stride):
                    Image.fromarray(frame).save(output / "comparison.png")
        finally:
            try:
                encoder.stdin.close()
            finally:
                returncode = encoder.wait()
        if returncode:
            raise RuntimeError(f"Video encoder exited with status {returncode}")
    write_json(output / "report.json", dict(
        task=task, frames=frames, frames_per_second=fps, playback_speed=1.0,
        policies=[dict(**entry, effective_configuration=env.effective_configuration(),
                       episode=episode)
                  for entry, episode, env in zip(entries, episodes, envs)],
        failed_panels=("Zero actuator torque from the first failure"
                       if continue_after_failure else
                       "Unscored planning after corridor failure, passive after physical stop"),
        desired_velocity_override=desired_velocity,
        initial_velocity_noise_override=initial_velocity_noise,
        policy_control_override=policy_control,
        visual_changes=["camera follows lateral motion after failure",
                        "headlight", "text overlay"],
    ))
    write_json(output / "provenance.json", capture_provenance(inputs))
    write_json(output / "traces.json", dict(
        requested_velocity_m_s=task["desired_velocity"],
        policies=[dict(label=entry["label"], samples=trace, post_failure_samples=passive)
                  for entry, trace, passive in zip(entries, traces, post_failure)],
    ))
    return episodes
