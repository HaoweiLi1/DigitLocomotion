"""Plot training scores."""

import argparse
from pathlib import Path

from src.learning.plots import plot_score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Score text file")
    parser.add_argument("--kind", choices=["scores"], default="scores")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_score(args.title or "Episode scores", args.scores, args.output)
    return 0
