"""Small file and subprocess helpers shared by experiment commands."""

import json
from pathlib import Path
import subprocess
import time


def write_json(path: Path, value) -> None:
    """Replace one report atomically, rejecting non-finite numbers."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_scenario(path: Path) -> tuple[dict, Path, str | None]:
    """Load a named benchmark or a scenario file and resolve its local grid."""
    from src.paths import CONFIGS
    from src.simulation.terrain import resolve_terrain

    name = None
    if path.is_file():
        scenario = json.loads(path.read_text())
    else:
        name = str(path)
        path = CONFIGS / "terrain/scenarios.json"
        scenarios = json.loads(path.read_text())
        if name not in scenarios:
            raise ValueError(f"Expected a scenario file or one of {', '.join(scenarios)}")
        scenario = scenarios[name]
    if "terrain_config" in scenario:
        scenario["terrain_config"] = resolve_terrain(scenario["terrain_config"], path.parent)
    return scenario, path, name


def command_plan(entries: list[str]) -> list[list[float]]:
    """Parse command times in seconds and speeds in m/s."""
    plan = []
    try:
        for entry in entries:
            time_s, speed = entry.split(":")
            plan.append([float(time_s), float(speed)])
    except ValueError as exc:
        raise ValueError("Command plan entries are TIME:SPEED pairs") from exc
    return plan


def variation_fields(entries: list[str]) -> dict:
    """Parse KEY=VALUE command-line entries into a model variation with float values."""
    fields = {}
    for entry in entries:
        try:
            key, value = entry.split("=")
            fields[key] = float(value)
        except ValueError as exc:
            message = "Model variation entries are KEY=VALUE pairs with numeric values"
            raise ValueError(message) from exc
    return fields


def run_job(job: dict, root: Path) -> dict:
    """Run one explicit command in an isolated process and retain its output and exit code."""
    start = time.monotonic()
    with Path(job["log"]).open("x") as log:
        result = subprocess.run(job["command"], cwd=root, stdout=log, stderr=subprocess.STDOUT)
    return dict(**job, exit_code=result.returncode, wall_seconds=time.monotonic() - start)
