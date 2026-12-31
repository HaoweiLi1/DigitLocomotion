"""Bounded Digit PyBullet model and passive-dynamics checks."""

import argparse
import json
from pathlib import Path
import numpy as np
import pybullet as pb
from src.simulation.bullet import BulletSimulation


def run_simulation(steps=4000, gui=False):
    p = BulletSimulation(gui=gui)
    try:
        for _ in range(steps):
            p.step()
        position, orientation = pb.getBasePositionAndOrientation(
            p.robot_id, physicsClientId=p.server_id
        )
        return dict(
            robot="digit",
            steps=steps,
            duration=p.simulation_time,
            completed=bool(np.isfinite(position + orientation).all()),
            final_base_position=list(position),
            constraints=pb.getNumConstraints(physicsClientId=p.server_id),
            mode="passive dynamics; no walking controller applied",
        )
    finally:
        p.disconnect()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps <= 0:
        parser.error("Steps must be positive")
    if args.report.exists():
        parser.error("Report exists; use a new path")
    result = run_simulation(args.steps, args.gui)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if result["completed"] else 1
