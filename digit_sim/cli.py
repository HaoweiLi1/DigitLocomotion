"""Run a Digit demo, log joint states and torques, and optionally record an MP4."""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

from .balance import Gait
from .simulation import JOINTS, MOTOR_LIMITS, ROOT, TOE_KD, TOE_KP, DigitSimulation, pd_torque

LABELS = {
    "walk": ("Walking", "Motors on", "#82ceff"),
    "stand": ("Standing", "Motors on", "#82ceff"),
    "release": ("Fall test", "Motors off", "#ffbb70"),
    "drop": ("Drop test", "Motors off", "#ffbb70"),
    "viewer": ("Model view", "Fixed pose", "#d3e3ed"),
    "pd": ("PD control", "Fixed base", "#d3e3ed"),
    "replay": ("Torque replay", "Fixed base", "#d3e3ed"),
}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Use the system font when available for the recording overlay."""
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def render(
    sim: DigitSimulation, t: float, duration: float, width: int, height: int, orbit: bool
) -> Image.Image:
    """Render one frame at simulation time t in seconds."""
    base, _ = p.getBasePositionAndOrientation(sim.robot)
    target = [base[0], base[1], 1.20 if sim.scenario in ("pd", "replay") else 0.80]
    yaw = 35 + (300 * t / duration if orbit else 0)
    distance = 3.65 if sim.scenario in ("pd", "replay") else 3.15
    if sim.balance:
        target = [0.45 if sim.scenario == "walk" else 0, 0, 0.83]
        distance = 2.65
        yaw += -20 if sim.scenario == "walk" else 20
    view = p.computeViewMatrixFromYawPitchRoll(target, distance, yaw, -12, 0, 2)
    proj = p.computeProjectionMatrixFOV(48, width / height, 0.05, 50)
    pixels = p.getCameraImage(
        width,
        height,
        view,
        proj,
        renderer=p.ER_TINY_RENDERER,
        lightDirection=[-3, -4, 8],
        shadow=0,
    )[2]
    img = Image.fromarray(np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)[:, :, :3])
    draw = ImageDraw.Draw(img)
    title, status, color = LABELS[sim.scenario]
    scale = min(width / 1280, height / 720)
    center = round(54 * scale)
    pad = round(36 * scale)
    draw.rectangle((0, 0, width, 2 * center), fill="#122538")
    draw.text((pad, center), title, fill="white", font=font(max(1, round(58 * scale))), anchor="lm")
    badge = width - round(200 * scale)
    draw.rounded_rectangle(
        (width - round(364 * scale), pad // 2, width - pad, 2 * center - pad // 2),
        radius=round(14 * scale),
        fill=color,
    )
    draw.text(
        (badge, center), status, fill="#122538", font=font(max(1, round(48 * scale))), anchor="mm"
    )
    return img


def parse_args() -> tuple[argparse.Namespace, list[dict[str, str]] | None]:
    """Read scenario, control and recording options."""
    parser = argparse.ArgumentParser(prog="python -m digit_sim", description=__doc__)
    parser.add_argument(
        "--scenario", choices=LABELS, default="walk", help="demo to run (default: walk)"
    )
    gait = parser.add_argument_group("walking")
    gait.add_argument(
        "--step-length", type=float, help=f"forward step in m, normally {Gait.step_length}"
    )
    gait.add_argument(
        "--step-time", type=float, help=f"seconds per step, normally {Gait.step_time}"
    )
    gait.add_argument(
        "--step-height", type=float, help=f"swing lift target in m, normally {Gait.step_height}"
    )
    parser.add_argument("--duration", type=float, default=8, help="simulated seconds (default: 8)")
    parser.add_argument(
        "--dt", type=float, default=0.0005, help="physics step in seconds (default: 0.0005)"
    )
    parser.add_argument("--gui", action="store_true", help="open the PyBullet viewer")
    parser.add_argument("--realtime", action="store_true", help="pace playback to simulated time")
    parser.add_argument(
        "--trajectory", choices=["constant", "sine"], default="constant", help="PD joint reference"
    )
    parser.add_argument(
        "--kp", type=float, default=300, help="hip and knee position gain (N m/rad)"
    )
    parser.add_argument(
        "--kd", type=float, default=15, help="hip and knee velocity gain (N m s/rad)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="log directory (a fresh data/<scenario> directory by default)",
    )
    parser.add_argument("--record", type=Path, help="output MP4 path")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--orbit", action="store_true", help="rotate the recording camera")
    parser.add_argument(
        "--input", type=Path, help="PD telemetry.csv supplies replay timing and commanded torques"
    )
    args = parser.parse_args()
    changes = {k: v for k, v in vars(args).items() if k.startswith("step_") and v is not None}
    if changes and args.scenario != "walk":
        parser.error("step options require --scenario walk")
    if not all(math.isfinite(x) and x > 0 for x in changes.values()):
        parser.error("step length, time and height must be finite and positive")
    args.gait = Gait(**changes)
    if not all(
        math.isfinite(v) and v > 0
        for v in (args.duration, args.dt, args.fps, args.width, args.height)
    ):
        parser.error("duration, dt, fps and dimensions must be finite and positive")
    if args.scenario in ("stand", "walk") and args.dt != 0.0005:
        parser.error("stand and walk use a fixed 0.0005 s physics step")
    if args.width % 2 or args.height % 2:
        parser.error("video dimensions must be even")
    if args.record and not shutil.which("ffmpeg"):
        parser.error("MP4 recording requires ffmpeg on PATH")
    rows = None
    if args.scenario == "replay":
        if not args.input:
            parser.error("replay requires --input path/to/telemetry.csv")
        try:
            rows, args.dt = load_replay(args.input)
        except (KeyError, ValueError, TypeError, OSError) as error:
            parser.error(f"invalid replay file: {error}")
        args.duration = (len(rows) - 1) * args.dt
    try:
        args.output = prepare_output(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return args, rows


def prepare_output(args: argparse.Namespace) -> Path:
    """Reserve a fresh default directory or check explicit files before opening any of them."""
    output = args.output
    if output is None:
        root = ROOT / "data"
        output = root / args.scenario
        number = 1
        while output.exists():
            number += 1
            output = root / f"{args.scenario}-{number}"
    paths = [output / "telemetry.csv", output / "summary.json"]
    paths.extend(path for path in (args.record, args.screenshot) if path)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("choose distinct output paths for logs and media")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise ValueError(f"refusing to overwrite {path}. Choose a new output path")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    return output


def load_replay(path: Path) -> tuple[list[dict[str, str]], float]:
    """Read PD samples and infer the physics step from the timestamps."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError("torque replay requires at least two telemetry rows")
    if any(f"{field}_{name}" not in rows[0] for field in ("tau", "target") for name in JOINTS):
        raise ValueError("expected torque and target columns for all 12 motors")
    if "left_load_n" in rows[0]:
        raise ValueError("replay needs fixed-base PD commands, not servo measurements")
    torques = np.array([[float(row[f"tau_{name}"]) for name in JOINTS] for row in rows])
    if not np.isfinite(torques).all() or (np.abs(torques) > MOTOR_LIMITS).any():
        raise ValueError("torques must be finite and within the model limits")
    times = np.array([float(row["time_s"]) for row in rows])
    dt = float(times[1] - times[0])
    if not np.isfinite(times).all() or dt <= 0 or not np.allclose(np.diff(times), dt):
        raise ValueError("replay timestamps must be uniformly spaced")
    return rows, dt


def start_recording(args: argparse.Namespace) -> subprocess.Popen:
    """Encode RGB frames from stdin as an H.264 video."""
    return subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{args.width}x{args.height}",
            "-r",
            str(args.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.record),
        ],
        stdin=subprocess.PIPE,
    )


def main() -> None:
    """Run the selected demo and save its telemetry and summary."""
    args, rows = parse_args()
    print(f"Saving logs to {args.output}", file=sys.stderr)
    sim = DigitSimulation(args.scenario, args.dt, args.gui)
    encoder = start_recording(args) if args.record else None
    steps = round(args.duration / args.dt)
    errors, heights, contact_min, max_torque, first_contact = [], [], 0.0, 0.0, None
    frames, snapshot_done = 0, False
    started = time.monotonic()
    header = [
        "time_s",
        "base_x_m",
        "base_y_m",
        "base_z_m",
        "ground_contacts",
        "min_contact_distance_m",
    ]
    header += [f"{prefix}_{name}" for prefix in ("q", "qd", "target", "tau") for name in JOINTS]
    balance = sim.balance
    if balance:
        header.extend(["roll_rad", "pitch_rad", "yaw_rad"])
        for side in ("left", "right"):
            header.extend([f"{side}_foot_x_m", f"{side}_foot_z_m", f"{side}_load_n"])
        initial_x = p.getBasePositionAndOrientation(sim.robot)[0][0]
        peak_tilt = 0.0
    try:
        with (args.output / "telemetry.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for step in range(steps + 1):
                t = step * args.dt
                q, qd = sim.state()
                if balance:
                    if step % 2 == 0:
                        target = args.gait.target(sim, t)
                    # PyBullet reports the servo torque from the preceding physics step.
                    tau = np.array([s[3] for s in p.getJointStates(sim.robot, sim.active)])
                else:
                    target, target_v = sim.reference(t, args.trajectory)
                    tau = np.zeros(len(JOINTS))
                    if args.scenario == "pd":
                        tau = pd_torque(q, qd, target, target_v, args.kp, args.kd)
                    elif rows is not None:
                        tau = np.array([float(rows[step][f"tau_{name}"]) for name in JOINTS])
                        target = np.array([float(rows[step][f"target_{name}"]) for name in JOINTS])
                base, orientation = p.getBasePositionAndOrientation(sim.robot)
                if not np.isfinite(np.r_[q, qd, tau, base, orientation]).all():
                    raise RuntimeError(f"non-finite simulation state at {t:.6f} s")
                contacts = p.getContactPoints(sim.robot, sim.ground)
                minimum = min([c[8] for c in contacts], default=0.0)
                if contacts and first_contact is None:
                    first_contact = t
                contact_min = min(contact_min, minimum)
                heights.append(base[2])
                max_torque = max(max_torque, float(np.max(np.abs(tau))))
                if args.scenario == "pd":
                    errors.append((q - target) ** 2)
                row = [t, *base, len(contacts), minimum, *q, *qd, *target, *tau]
                if balance:
                    row.extend(p.getEulerFromQuaternion(orientation))
                    peak_tilt = max(
                        peak_tilt,
                        math.acos(np.clip(p.getMatrixFromQuaternion(orientation)[8], -1, 1)),
                    )
                    for foot, state in zip(
                        sim.feet,
                        p.getLinkStates(sim.robot, sim.feet, computeForwardKinematics=True),
                    ):
                        load = sum(c[9] for c in contacts if c[3] == foot)
                        row.extend([state[0][0], state[0][2], load])
                writer.writerow(row)
                # Emit each video frame as soon as simulation time reaches its timestamp.
                while (
                    encoder
                    and frames / args.fps <= t + 1e-10
                    and frames < math.ceil(args.duration * args.fps)
                ):
                    img = render(
                        sim,
                        frames / args.fps,
                        args.duration,
                        args.width,
                        args.height,
                        args.orbit,
                    )
                    encoder.stdin.write(img.tobytes())
                    frames += 1
                if args.screenshot and not snapshot_done and t >= min(1.0, args.duration / 2):
                    render(sim, t, args.duration, args.width, args.height, args.orbit).save(
                        args.screenshot
                    )
                    snapshot_done = True
                if step < steps and args.scenario != "viewer":
                    sim.step(target if balance else tau)
                if args.realtime:
                    remaining = started + t - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
        if encoder:
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed while recording")
        summary = dict(
            scenario=args.scenario,
            duration_s=steps * args.dt,
            dt_s=args.dt,
            physics_steps=steps if args.scenario != "viewer" else 0,
            samples=steps + 1,
            joints=sim.joint_count,
            controlled_joints=len(JOINTS),
            closed_loop_constraints=len(sim.constraints),
            fixed_base=sim.fixed_base,
            model=str(sim.model.relative_to(ROOT)),
            trajectory=args.trajectory if args.scenario == "pd" else None,
            kp=args.kp if args.scenario == "pd" else None,
            kd=args.kd if args.scenario == "pd" else None,
            toe_kp=TOE_KP if args.scenario == "pd" else None,
            toe_kd=TOE_KD if args.scenario == "pd" else None,
            torque_limits_nm=MOTOR_LIMITS.tolist(),
            contact_erp=0.2,
            solver_iterations=100,
            gravity_m_s2=-9.8,
            base_height_initial_m=heights[0],
            base_height_final_m=heights[-1],
            base_height_min_m=min(heights),
            first_ground_contact_s=first_contact,
            min_contact_distance_m=contact_min,
            max_commanded_torque_nm=max_torque,
            joint_tracking_rmse_rad=float(np.sqrt(np.mean(errors)))
            if args.scenario == "pd"
            else None,
            finite_states=True,
            recorded_frames=frames,
            fps=args.fps if encoder else None,
            video=str(args.record) if args.record else None,
            pybullet=version("pybullet"),
            numpy=version("numpy"),
            wall_seconds=round(time.monotonic() - started, 3),
        )
        if balance:
            summary.update(
                forward_distance_m=base[0] - initial_x,
                peak_tilt_rad=peak_tilt,
                max_applied_torque_nm=summary.pop("max_commanded_torque_nm"),
            )
        if args.scenario == "walk":
            summary["gait"] = asdict(args.gait)
        with (args.output / "summary.json").open("x") as f:
            f.write(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    finally:
        if encoder and encoder.poll() is None:
            encoder.stdin.close()
            encoder.wait()
        sim.close()
