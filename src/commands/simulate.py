"""Numeric standing and walking commands with shared MuJoCo recording and diagnostics."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import numpy as np
import mujoco

from src.paths import ROOT, feedback_config
from src.simulation.mujoco import MujocoSimulation
from src.reference import METHOD_NAMES
from src.robot import (
    MOTOR_NAMES,
    read_mujoco,
    digit_id,
    model_torque_limits,
    TORQUE_LIMITS,
)
from src.control.pd import FeedforwardPD
from src.control.speed_envelope import SpeedEnvelope
from src.simulation.mapping import digit_sole_pose


def state_metrics(m, d):
    quaternion = d.qpos[3:7]
    tilt = math.acos(float(np.clip(1 - 2 * (quaternion[1] ** 2 + quaternion[2] ** 2), -1, 1)))
    equality = d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]
    return dict(
        base_z=float(d.qpos[2]),
        base_position=d.qpos[:3].tolist(),
        tilt=tilt,
        contacts=int(d.ncon),
        quaternion_norm_error=float(abs(np.linalg.norm(quaternion) - 1)),
        equality_residual=float(np.max(abs(equality))) if equality.size else 0.0,
        penetration=float(max(0.0, -min([c.dist for c in d.contact], default=0.0))),
        max_joint_speed=float(np.max(abs(d.qvel))),
    )


def simulate(
    mode="numeric",
    steps=20000,
    gui=False,
    qpos=None,
    qvel=None,
    vx=0.0,
    vy=0.0,
    turn=0.0,
    sway=None,
    limit_torque=False,
    torque_source="cpp",
    model=None,
    perturbation=0.0,
    save_seed=None,
    video=None,
    modified_base=False,
    period=None,
    reference_initial="baseline",
    motion_scale=1.0,
    compensation_scale=1.0,
    kd_scale=1.0,
    standing_height=None,
    open_loop_fourier=False,
    straight=False,
    report_path=None,
):
    """Run a fixed controller through MuJoCo and return physical-state diagnostics.

    ``mode`` is selected by the command dispatcher, never by a standing CLI option.
    Steps are physics steps; reported positions, angles, time and torques use SI units.
    """
    from src.reference.alip import AlipReference, alip

    outputs = [Path(path) for path in (report_path, video) if path]
    if save_seed:
        save_seed = Path(save_seed)
        velocity = save_seed.with_name(save_seed.stem + "_qvel.txt")
        metadata = save_seed.with_suffix(".json")
        outputs.extend((save_seed, velocity, metadata))
    resolved = [path.resolve() for path in outputs]
    if len(set(resolved)) != len(outputs) or any(
        parent in resolved for path in resolved for parent in path.parents
    ):
        raise ValueError("Report, video and seed files must have distinct paths")
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")
    if mode not in ("numeric", "walking", "fourier"):
        raise ValueError("Supported simulations are numeric standing, walking and Fourier")
    if straight and (mode == "numeric" or vy or turn or open_loop_fourier or not limit_torque):
        raise ValueError("Straight walking requires vx, zero vy/turn, and enabled torque limits")
    tracking_config = None
    if straight:
        name = "alip" if mode == "walking" else "fourier"
        tracking_config = feedback_config(f"straight_{name}")
    if torque_source == "outer-pd" and mode != "walking":
        raise ValueError("--outer-pd requires walking; Fourier already uses PD")
    outer_pd = mode == "fourier" or (mode == "walking" and torque_source == "outer-pd")
    if (kd_scale != 1 or compensation_scale != 1) and not outer_pd:
        raise ValueError("PD scales require Fourier or walking --outer-pd")
    if standing_height is not None and mode != "numeric":
        raise ValueError("Standing height requires numeric standing")
    if period is not None and mode not in ("walking", "fourier"):
        raise ValueError("Step period requires walking or Fourier")
    if turn and mode != "walking":
        raise ValueError("Turn rate requires walking")
    if sway and mode != "numeric":
        raise ValueError("Sway requires numeric standing")
    if (vx or vy) and mode not in ("walking", "fourier"):
        raise ValueError("Velocity commands require walking or Fourier")
    if (
        modified_base or motion_scale != 1 or reference_initial != "baseline" or open_loop_fourier
    ) and mode != "fourier":
        raise ValueError("Fourier options require the fourier command")
    p = MujocoSimulation(model)
    p.initialize(qpos or "", qvel or "")
    envelope = SpeedEnvelope(p)
    startup = None
    if mode == "fourier" and not open_loop_fourier:
        from src.reference.startup import prepare_fourier

        startup = prepare_fourier(p, envelope, limit_torque)
    if perturbation:
        p.d.qvel[0] += perturbation
        mujoco.mj_forward(p.m, p.d)
    initial = state_metrics(p.m, p.d)
    if mode in ("numeric", "walking"):
        ref = AlipReference(1 if mode == "numeric" else 2, tracking_config=tracking_config)
        ref.initialize()
        ref.controller.enable_effective_torque_limits = limit_torque
        ref.controller.turn_rate = turn
        if standing_height is not None:
            ref.controller.standing_height = standing_height
        if period is not None:
            ref.controller.step_period = period
        if sway:
            setattr(ref.controller, "sway_" + sway, True)
        controller = (
            FeedforwardPD(limit_torque=limit_torque) if torque_source == "outer-pd" else None
        )
        if controller and mode != "walking":
            raise ValueError(
                "Outer PD requires walking references; standing references are not exported"
            )
    elif mode == "fourier":
        from src.reference.fourier import FourierReference

        cfg = json.loads((ROOT / "configs/fourier.json").read_text())
        ref = FourierReference(balance_feedback=not open_loop_fourier,
                               tracking_config=tracking_config)
        coefficients = np.asarray(cfg["fourier_coefficients"])
        coefficients[:-1] *= motion_scale
        q0 = np.asarray(cfg["initial_target_position"])
        dq0 = np.asarray(cfg["initial_target_velocity"])
        if reference_initial == "current-pose":
            obs = read_mujoco(p.m, p.d, alip.Observation())
            q0 = np.array(obs.motor.position[:12], copy=True)
            dq0 = np.zeros(12)
        ref.initialize(coefficients, q0, dq0, modified_base,
                       straight_com_height_min_m=cfg.get("straight_com_height_min_m"))
        modified_base = ref.modified_base_motion
        if period is not None:
            ref.duration = period
        controller = FeedforwardPD(limit_torque=limit_torque)
    if controller and mode in ("fourier", "walking"):
        controller.torque_limits = model_torque_limits(p.m, MOTOR_NAMES[:12], TORQUE_LIMITS[:12])
        controller.kd *= kd_scale
        controller.feed_forward_torque = {
            k: v * compensation_scale for k, v in controller.feed_forward_torque.items()
        }
    report = dict(
        mode=mode,
        method_name=(METHOD_NAMES[("alip" if mode == "walking" else "fourier")
                                 + ("-straight" if straight else "")]
                     if mode != "numeric" else "Numeric Standing"),
        controller_version=("fourier-straight-v2" if mode == "fourier" else "straight-v1")
        if straight else "original",
        tracking_config=tracking_config,
        com_height_interval_m=[ref.balance.height_min, ref.balance.height]
        if straight and mode == "fourier" else None,
        steps_requested=steps,
        steps_completed=0,
        target_duration=float(steps * p.m.opt.timestep),
        time_only_stance=mode == "walking",
        torque_source=torque_source,
        modified_base=modified_base,
        step_period=(ref.controller.step_period if mode == "walking" else ref.duration)
        if straight else period,
        fourier_trajectory=("phase-harmonic" if straight else "fixed-joint-coefficients")
        if mode == "fourier" else None,
        reference_initial=reference_initial,
        motion_scale=motion_scale,
        fourier_balance_feedback=mode == "fourier" and not open_loop_fourier,
        startup=startup,
        balance_ik_residual_max=0.0,
        compensation_scale=compensation_scale,
        kd_scale=kd_scale,
        standing_height=standing_height,
        model=str(p.model_path),
        qpos_source=p.qpos_source,
        qvel_source=str(qvel) if qvel else "zero initial velocity",
        initial=initial,
        velocity_command=[vx, vy],
        turn_rate=turn,
        sway=sway,
        initial_forward_velocity_perturbation=perturbation,
        torque_limits_enabled=limit_torque,
        torque_limit_events=0,
        effective_torque_peak=0.0,
        motor_torque_min=[0.0] * p.m.nu,
        motor_torque_max=[0.0] * p.m.nu,
        min_base_z=initial["base_z"],
        max_base_z=initial["base_z"],
        max_tilt=initial["tilt"],
        stance_switches=0,
        stance_events=[],
        joint_tracking_rmse=0.0,
        foot_separation_min=None,
        foot_separation_max=None,
        closure_residual_max=0.0,
        failure=None,
    )
    warning_start = np.array([w.number for w in p.d.warning])
    aid = [digit_id(p.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in MOTOR_NAMES]
    foot_ids = [digit_id(p.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left-foot", "right-foot")]
    previous_stance = None
    squared_error = 0.0
    error_count = 0
    tail = []
    viewer_context = nullcontext(None)
    if gui:
        import mujoco.viewer as viewer_module

        viewer_context = viewer_module.launch_passive(p.m, p.d)
    renderer = None
    encoder = None
    if video:
        import subprocess

        p.m.vis.global_.offwidth = 1280
        p.m.vis.global_.offheight = 720
        renderer = mujoco.Renderer(p.m, height=720, width=1280)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 3.6
        camera.azimuth = 125
        camera.elevation = -15
        video = Path(video)
        video.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1280x720",
                "-r",
                "30",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(video),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        with viewer_context as viewer:
            for step in range(steps):
                if mode != "fourier":
                    cmd, obs, q, dq, qd, dqd, st = ref.update(p, [vx, vy])
                    stance = int(st[0]) if mode == "walking" else None
                    if controller:
                        torque, names = controller.update(q, dq, qd, dqd, stance)
                    else:
                        motors = np.array(cmd.motors, copy=True)
                        effort = motors["torque"] + motors["damping"] * (motors["velocity"] - dq)
                        torque = [effort[i] for i, j in enumerate(aid) if j >= 0]
                        names = [n for n, j in zip(MOTOR_NAMES, aid) if j >= 0]
                else:
                    obs, q, dq, qd, dqd, st, _, _ = ref.update(p.m, p.d, (vx, vy))
                    stance = int(st[0])
                    report["closure_residual_max"] = max(
                        report["closure_residual_max"], ref.closure.last_residual
                    )
                    if ref.balance is not None:
                        report["balance_ik_residual_max"] = max(
                            report["balance_ik_residual_max"], ref.balance.last_residual
                        )
                    torque, names = controller.update(q, dq, qd, dqd, stance)
                if mode in ("walking", "fourier"):
                    squared_error += float(np.sum((q[:12] - qd[:12]) ** 2))
                    error_count += 12
                if stance is not None:
                    if previous_stance is not None and stance != previous_stance:
                        report["stance_switches"] += 1
                        report["stance_events"].append(
                            dict(
                                time=float(p.d.time),
                                stance=stance,
                                left_foot=digit_sole_pose(p.m, p.d, "left")[1].tolist(),
                                right_foot=digit_sole_pose(p.m, p.d, "right")[1].tolist(),
                            )
                        )
                    previous_stance = stance
                p.step(envelope.apply(torque, names, p.motor_speed()), names)
                state = state_metrics(p.m, p.d)
                report["steps_completed"] = step + 1
                report["min_base_z"] = min(report["min_base_z"], state["base_z"])
                report["max_base_z"] = max(report["max_base_z"], state["base_z"])
                report["max_tilt"] = max(report["max_tilt"], state["tilt"])
                forces = p.d.actuator_force * p.m.actuator_gear[:, 0]
                if forces.size:
                    report["effective_torque_peak"] = max(
                        report["effective_torque_peak"], float(np.max(abs(forces)))
                    )
                    report["motor_torque_min"] = np.minimum(
                        report["motor_torque_min"], forces
                    ).tolist()
                    report["motor_torque_max"] = np.maximum(
                        report["motor_torque_max"], forces
                    ).tolist()
                if min(foot_ids) >= 0:
                    sep = float(
                        np.linalg.norm(
                            (
                                digit_sole_pose(p.m, p.d, "left")[1]
                                - digit_sole_pose(p.m, p.d, "right")[1]
                            )[:2]
                        )
                    )
                    report["foot_separation_min"] = (
                        sep
                        if report["foot_separation_min"] is None
                        else min(report["foot_separation_min"], sep)
                    )
                    report["foot_separation_max"] = (
                        sep
                        if report["foot_separation_max"] is None
                        else max(report["foot_separation_max"], sep)
                    )
                if step % max(1, int(0.01 / p.m.opt.timestep)) == 0:
                    tail.append(
                        [float(p.d.time), state["base_z"], state["tilt"], state["max_joint_speed"]]
                    )
                    tail = tail[-100:]
                if state["base_z"] < 0.5 or state["tilt"] > 0.8:
                    raise RuntimeError(
                        f"State boundary exceeded: z={state['base_z']}, tilt={state['tilt']}"
                    )
                if np.any(np.array([w.number for w in p.d.warning]) > warning_start):
                    raise RuntimeError("New MuJoCo warning")
                if viewer:
                    viewer.sync()
                if renderer and step % max(1, round(1 / (30 * p.m.opt.timestep))) == 0:
                    camera.lookat[:] = p.d.qpos[:3]
                    camera.lookat[2] = 0.8
                    renderer.update_scene(p.d, camera=camera)
                    encoder.stdin.write(renderer.render().tobytes())
        report["completed"] = True
    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        report["completed"] = False
    finally:
        if encoder:
            encoder.stdin.close()
            code = encoder.wait(timeout=60)
            if code:
                report["failure"] = f"Video encoder exited {code}"
                report["completed"] = False
            report["video"] = str(video)
            # MuJoCo 2.3.7 has no Renderer.close(); release native contexts while EGL is alive.
            renderer._mjr_context.free()
            renderer._gl_context.free()
    report["peak_motor_speed_rad_s"] = dict(zip(p.motor_names, p.peak_motor_speed.tolist()))
    report["motor_speed_limits_rad_s"] = dict(zip(p.motor_names, p.motor_speed_limits.tolist()))
    report["speed_braking_steps"] = envelope.braking_steps
    report["duration"] = float(p.d.time)
    report["final"] = state_metrics(p.m, p.d)
    report["final_base_position"] = p.d.qpos[:3].tolist()
    report["warnings"] = [int(w.number) for w in p.d.warning]
    report["joint_tracking_rmse"] = math.sqrt(squared_error / max(error_count, 1))
    report["torque_limit_events"] = int(
        controller.torque_limit_events
        if controller
        else ref.controller.torque_limit_events
    )
    report["tail_samples"] = tail
    if save_seed:
        sample = np.array(tail)
        settled = (
            report["completed"]
            and len(tail) >= 100
            and report["final"]["equality_residual"] < 0.001
            and report["final"]["tilt"] < 0.15
            and report["final"]["contacts"] > 0
            and np.ptp(sample[:, 1]) < 0.002
            and np.max(sample[:, 3]) < 0.15
        )
        report["steady_state_verified"] = bool(settled)
        if not settled:
            report["seed_validation_failure"] = (
                "Seed generation did not meet the one-second settling criteria"
            )
            report["failure"] = report["failure"] or report["seed_validation_failure"]
            report["completed"] = False
        else:
            save_seed.parent.mkdir(parents=True, exist_ok=True)
            for path, values in ((save_seed, p.d.qpos), (velocity, p.d.qvel)):
                with path.open("x") as stream:
                    np.savetxt(stream, values, fmt="%.17g")
            report["origin"] = "Settled pose from PD simulation"
            with metadata.open("x") as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: list[str] | None = None, *, mode: str = "numeric") -> int:
    """Parse task-specific options; the entry-point command fixes the controller."""
    descriptions = {
        "numeric": "Simulate balanced numeric standing in MuJoCo.",
        "walking": "Simulate ALIP walking in MuJoCo.",
        "fourier": "Simulate balanced Fourier walking in MuJoCo.",
    }
    parser = argparse.ArgumentParser(description=descriptions[mode], allow_abbrev=False)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--qpos")
    parser.add_argument("--qvel")
    parser.add_argument("--model")
    parser.add_argument("--limit-torque", action="store_true")
    parser.add_argument("--perturbation", type=float, default=0)
    parser.add_argument("--save-seed", metavar="POSE.txt",
                        help="Save a settled pose, POSE_qvel.txt and POSE.json to new files")
    parser.add_argument("--video")
    parser.add_argument("--report", required=True)
    if mode == "numeric":
        parser.add_argument("--standing-height", type=float)
        parser.add_argument("--sway", choices=["yaw", "pitch", "roll", "crouch"])
    else:
        parser.add_argument("--vx", type=float, default=0)
        parser.add_argument("--straight", action="store_true",
                            help="Use the corrected world-frame straight walking controller")
        parser.add_argument("--vy", type=float, default=0)
        parser.add_argument("--period", type=float)
        parser.add_argument("--compensation-scale", type=float, default=1.0)
        parser.add_argument("--kd-scale", type=float, default=1.0)
        if mode == "walking":
            parser.add_argument("--turn", type=float, default=0)
            parser.add_argument("--outer-pd", action="store_true")
        else:
            parser.add_argument("--modified-base", action="store_true")
            parser.add_argument(
                "--open-loop-fourier", action="store_true",
                help="Run the original Fourier gait without foot-placement feedback",
            )
            parser.add_argument(
                "--reference-initial", choices=["baseline", "current-pose"], default="baseline"
            )
            parser.add_argument("--motion-scale", type=float, default=1.0)
    args = parser.parse_args(argv)
    out = Path(args.report)
    if args.steps <= 0:
        parser.error("Steps must be positive")
    values = vars(args)
    values.pop("report")
    values["torque_source"] = "outer-pd" if values.pop("outer_pd", False) else "cpp"
    try:
        result = simulate(mode=mode, report_path=out, **values)
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in ("tail_samples", "stance_events", "motor_torque_min", "motor_torque_max")
            },
            indent=2,
        )
    )
    return 0 if result["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
