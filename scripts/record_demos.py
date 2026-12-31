"""Regenerate the README clips, posters, GIF previews and showcase."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = [
    ("walking", "walk", 11, []),
    ("standing", "stand", 8, []),
    ("model-orbit", "viewer", 8, ["--orbit"]),
    ("suspended-pd", "pd", 12, ["--trajectory", "sine"]),
    ("uncontrolled-release", "release", 6, []),
    ("drop-contact", "drop", 6, []),
]


def main() -> None:
    """Record into a new directory, preserving previous recordings and published media."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demos"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} exists. Choose a new directory with --output")
    output.mkdir(parents=True)
    media = output / "media"
    for name, scenario, duration, extra in CLIPS:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "digit_sim",
                "--scenario",
                scenario,
                "--duration",
                str(duration),
                "--output",
                output / name,
                "--record",
                media / f"{name}.mp4",
                "--screenshot",
                media / f"{name}.png",
                *extra,
            ],
            cwd=ROOT,
            check=True,
        )
    for script in ("validate_demos.py", "build_media.py"):
        subprocess.run([sys.executable, ROOT / "scripts" / script, output], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
