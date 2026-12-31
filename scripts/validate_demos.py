"""Validate real demo artifacts and reproduce a PD run by replaying its torques."""

import argparse
import csv
import json
import platform
from datetime import date
import subprocess
import sys
from pathlib import Path
import numpy as np

from record_demos import CLIPS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_rows(path: Path) -> list[dict[str, str]]:
    """Read samples in simulation order."""
    with path.open() as f:
        return list(csv.DictReader(f))


def validate_balance(name: str, samples: np.ndarray, columns: list[str], summary: dict) -> dict:
    """Check measured upright posture, support, foot clearance and forward progress."""
    from digit_sim.balance import SETTLE_TIME
    from digit_sim.simulation import JOINTS, MOTOR_LIMITS

    data = dict(zip(columns, samples.T))
    t = data["time_s"]
    x, y = data["base_x_m"], data["base_y_m"]
    tilt = np.arccos(np.cos(data["roll_rad"]) * np.cos(data["pitch_rad"]))
    assert data["base_z_m"].min() > 1.1 and tilt.max() < 0.08, name
    assert abs(y).max() < 0.15, name
    for joint, limit in zip(JOINTS, MOTOR_LIMITS):
        assert abs(data[f"tau_{joint}"]).max() <= limit + 1e-6, joint
    if name == "standing":
        end = t >= t[-1] - 2
        assert abs(x - x[0]).max() < 0.05 and abs(y - y[0]).max() < 0.05
        assert np.ptp(x[end]) < 0.01 and np.ptp(y[end]) < 0.01
        for side in ("left", "right"):
            assert data[f"{side}_load_n"][end].mean() > 100
        return {"final_two_seconds_range_m": [float(np.ptp(x[end])), float(np.ptp(y[end]))]}

    assert x[-1] - x[0] > 0.65
    sides = ("left", "right")
    step_time = summary["gait"]["step_time"]
    steps = int((t[-1] - SETTLE_TIME) / step_time + 1e-8)
    assert steps > 0, "no complete steps"
    for step in range(steps):
        swing, support = sides[step % 2], sides[1 - step % 2]
        start = SETTLE_TIME + step * step_time
        window = (t >= start) & (t < start + step_time)
        foot_x = data[f"{swing}_foot_x_m"][window]
        foot_z = data[f"{swing}_foot_z_m"][window]
        load = data[f"{swing}_load_n"][window]
        opposite = data[f"{support}_load_n"][window]
        airborne = (load < 1) & (opposite > 100) & (foot_z > foot_z.min() + 0.015)
        assert airborne.sum() * (t[1] - t[0]) > 0.05, step
        assert load[: len(load) // 5].mean() > 20 and load[-len(load) // 5 :].mean() > 20, step
        assert foot_x[-1] - foot_x[0] > 0.06, step
        assert np.ptp(data[f"{support}_foot_x_m"][window]) < 0.04, step
    return {"alternating_steps_verified": steps}


def main() -> None:
    """Check the recorded demos and compare PD states against torque replay."""
    from digit_sim.simulation import JOINTS

    if not __debug__:
        raise RuntimeError("Run validation without Python optimization so assertions are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("data/demos"))
    output = parser.parse_args().output.resolve()
    report = {
        "date": date.today().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runs": {},
        "checks": [],
    }
    for name, scenario, duration, _ in CLIPS:
        summary = json.loads((output / f"{name}/summary.json").read_text())
        assert summary["scenario"] == scenario and summary["duration_s"] == duration, name
        rows = load_rows(output / f"{name}/telemetry.csv")
        assert len(rows) == summary["samples"], name
        if report["runs"]:
            first = next(iter(report["runs"].values()))
            assert summary["model"] == first["model"], name
            assert summary["torque_limits_nm"] == first["torque_limits_nm"], name
        assert summary["joints"] == 42 and summary["closed_loop_constraints"] == 6, name
        numeric = np.array([[float(v) for v in row.values()] for row in rows])
        assert np.isfinite(numeric).all(), name
        assert np.allclose(np.diff(numeric[:, 0]), summary["dt_s"]), name
        assert abs(numeric[-1, 0] - summary["duration_s"]) < 1e-9, name
        if name in ("walking", "standing"):
            assert not summary["fixed_base"] and summary["first_ground_contact_s"] is not None
            summary.update(validate_balance(name, numeric, list(rows[0]), summary))
        elif summary["fixed_base"]:
            assert np.ptp(numeric[:, 1:4], axis=0).max() < 1e-10, name
        else:
            assert summary["first_ground_contact_s"] is not None, name
            assert summary["base_height_final_m"] < summary["base_height_initial_m"] - 0.1, name
            assert np.max(np.abs(numeric[:, -12:])) == 0, name
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_streams",
                    "-show_format",
                    "-of",
                    "json",
                    str(output / f"media/{name}.mp4"),
                ]
            )
        )
        stream = probe["streams"][0]
        assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p", name
        assert (stream["width"], stream["height"]) == (1280, 720), name
        assert int(stream["nb_frames"]) == summary["recorded_frames"], name
        assert (
            abs(float(probe["format"]["duration"]) - summary["duration_s"]) < 1 / summary["fps"]
        ), name
        summary["video"] = f"media/{name}.mp4"
        report["runs"][name] = summary
        report["checks"].append(
            f"{name}: telemetry, timing, scenario behavior, MP4 metadata passed"
        )
    stand = load_rows(output / "standing/telemetry.csv")[0]
    release = load_rows(output / "uncontrolled-release/telemetry.csv")[0]
    assert all(stand[k] == release[k] for k in release if k.startswith(("base_", "q_", "qd_")))
    source = output / "suspended-pd/telemetry.csv"
    replay_dir = output / "torque-replay"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "digit_sim",
            "--scenario",
            "replay",
            "--input",
            str(source),
            "--output",
            str(replay_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    pd_rows, replay_rows = load_rows(source), load_rows(replay_dir / "telemetry.csv")
    assert len(pd_rows) == len(replay_rows)
    columns = [f"{prefix}_{name}" for prefix in ("q", "qd") for name in JOINTS]
    commands = [f"{prefix}_{name}" for prefix in ("target", "tau") for name in JOINTS]
    assert all(a[c] == b[c] for a, b in zip(pd_rows, replay_rows) for c in commands)
    error = max(
        abs(float(a[c]) - float(b[c])) for a, b in zip(pd_rows, replay_rows) for c in columns
    )
    assert error < 1e-8, f"torque replay differs from source by {error}"
    report["torque_replay_max_state_difference"] = error
    report["checks"].append("torque replay: all logged joint positions and velocities reproduced")
    report["passed"] = True
    target = output / "validation"
    target.mkdir(parents=True, exist_ok=True)
    with (target / "results.json").open("x") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(f"Passed {len(report['checks'])} artifact checks; replay max difference = {error:.3g}")


if __name__ == "__main__":
    main()
