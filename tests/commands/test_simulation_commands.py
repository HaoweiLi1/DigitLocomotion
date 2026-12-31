"""Public simulation commands select one controller and expose only its options."""

import json
import subprocess

import pytest

from src.cli import main
from src.commands import check


@pytest.mark.parametrize(
    "command,mode", [("simulate", "numeric"), ("walk", "walking"), ("fourier", "fourier")]
)
def test_simulation_commands_drive_real_dynamics(command, mode, tmp_path):
    report = tmp_path / f"{command}.json"
    assert main([command, "--steps", "80", "--limit-torque", "--report", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["mode"] == mode
    assert result["completed"] and result["steps_completed"] == 80
    assert result["torque_limits_enabled"] and not any(result["warnings"])
    assert result["effective_torque_peak"] > 0
    assert result["final"]["base_position"] != result["initial"]["base_position"]
    if mode == "numeric":
        assert result["stance_switches"] == 0
        assert result["duration"] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "options",
    [["--mode", "standing"], ["--mode", "numeric"], ["--mode", "analytic"], ["--vx", ".1"]],
)
def test_standing_rejects_mode_selection_and_walking_options(options, tmp_path):
    report = tmp_path / "standing.json"
    with pytest.raises(SystemExit) as error:
        main(["simulate", *options, "--report", str(report)])
    assert error.value.code == 2
    assert not report.exists()


@pytest.mark.parametrize("failure", [False, True])
def test_check_uses_current_commands_and_does_not_accept_failed_standing(
    failure, tmp_path, monkeypatch
):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        code = int(failure and "simulate" in command)
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(check.subprocess, "run", run)
    output = tmp_path / "checks"
    assert check.main(["--output", str(output), "--gui"]) == int(failure)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["passed"] is not failure
    assert all("--mode" not in command for command in calls)
    numeric = next(row for row in summary["checks"] if row["name"] == "numeric")
    assert numeric["passed"] is not failure
    assert any("walk" in command for command in calls)
    assert any("fourier" in command for command in calls)


@pytest.mark.parametrize("seed,report,video", [
    ("pose.json", "report.json", "movie.mp4"),
    ("pose.txt", "pose.json", "movie.mp4"),
    ("pose.txt", "report.json", "pose_qvel.txt"),
    ("pose.txt", "report.json", "report.json"),
    ("pose.txt", "pose.json/log.json", "movie.mp4"),
])
def test_output_aliases_are_rejected_before_simulation(tmp_path, seed, report, video):
    """An output must never double as a seed, its metadata or the recording."""
    with pytest.raises(SystemExit):
        main(["simulate", "--report", str(tmp_path / report), "--save-seed", str(tmp_path / seed),
              "--video", str(tmp_path / video)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["pose_qvel.txt", "pose.json", "movie.mp4"])
def test_existing_sidecars_are_preserved(tmp_path, name):
    """Check all derived outputs before creating any of them."""
    path = tmp_path / name
    path.write_text("keep")
    with pytest.raises(SystemExit):
        main(["simulate", "--report", str(tmp_path / "log.json"),
              "--save-seed", str(tmp_path / "pose.txt"), "--video", str(tmp_path / "movie.mp4")])
    assert list(tmp_path.iterdir()) == [path] and path.read_text() == "keep"
