"""Run native tests, Python contracts and the supported simulation workflows."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from src.paths import ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new output directory")
    output = args.output.resolve()
    output.mkdir(parents=True)
    results = []
    cli = [sys.executable, "-m", "src"]

    def run(name, command):
        with (output / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        results.append(
            {
                "name": name,
                "exit_code": result.returncode,
                "passed": result.returncode == 0,
            }
        )
        print(name, result.returncode, flush=True)

    run("native", ["ctest", "--test-dir", "build", "--output-on-failure", "--no-tests=error"])
    run(
        "python",
        [sys.executable, "-m", "pytest", "tests", "-q", f"--junitxml={output / 'pytest.xml'}"],
    )
    scenarios = [
        ("numeric", ["simulate"]),
        ("walking", ["walk"]),
        ("forward", ["walk", "--vx", ".05"]),
        ("backward", ["walk", "--vx", "-.05", "--vy", "-.02"]),
        ("lateral", ["walk", "--vy", ".02"]),
        ("turn", ["walk", "--turn", ".05"]),
        ("perturbation", ["walk", "--perturbation", ".1"]),
        ("sway", ["simulate", "--sway", "yaw"]),
        ("outer_pd", ["walk", "--outer-pd"]),
        ("fourier", ["fourier", "--straight", "--vx", ".3"]),
    ]
    for name, options in scenarios:
        run(
            name,
            cli
            + [
                *options,
                "--steps",
                "120000" if name == "numeric" else "20000",
                "--limit-torque",
                "--report",
                str(output / f"{name}.json"),
            ],
        )
    run(
        "bullet_digit",
        cli + ["bullet", "--steps", "4000", "--report", str(output / "bullet_digit.json")],
    )
    for algorithm in ("ddpg", "td3", "ppo", "sac"):
        training = output / f"training_{algorithm}"
        run(
            f"training_{algorithm}",
            cli
            + [
                "train",
                "--algorithm",
                algorithm,
                "--episodes",
                "3",
                "--max-steps",
                "80",
                "--warmup-steps",
                "16",
                "--batch-size",
                "16",
                "--rollout-steps",
                "64",
                "--epochs",
                "3",
                "--reward-version",
                "filtered-v2",
                "--output",
                str(training),
            ],
        )
        checkpoint = training / "checkpoint.pt"
        if checkpoint.exists():
            run(
                f"evaluation_{algorithm}",
                cli
                + [
                    "evaluate",
                    "--episodes",
                    "2",
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(output / f"evaluation_{algorithm}"),
                ],
            )
    run(
        "plot",
        cli
        + [
            "plot",
            str(output / "training_ddpg/scores.txt"),
            "--output",
            str(output / "scores.png"),
        ],
    )
    if args.gui:
        for mode, command in (("numeric", "simulate"), ("walking", "walk"), ("fourier", "fourier")):
            run(
                f"gui_{mode}",
                [
                    "xvfb-run",
                    "-a",
                    *cli,
                    command,
                    "--steps",
                    "100",
                    "--gui",
                    "--limit-torque",
                    "--report",
                    str(output / f"gui_{mode}.json"),
                ],
            )
    success = all(result["passed"] for result in results)
    (output / "summary.json").write_text(
        json.dumps({"passed": success, "checks": results}, indent=2) + "\n"
    )
    return 0 if success else 1
