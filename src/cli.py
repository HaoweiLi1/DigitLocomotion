"""One entry point for simulation, training, evaluation and functional checks."""

import argparse
import importlib
import sys

COMMANDS = {
    "simulate": "simulate",
    "walk": "simulate",
    "fourier": "simulate",
    "bullet": "bullet",
    "train": "train",
    "evaluate": "train",
    "benchmark": "benchmark",
    "baseline": "baseline",
    "push": "push",
    "replay": "replay",
    "check": "check",
    "plot": "plot",
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Start here     run --method alip-fb --seconds 6\n"
               "Compare        run --method alip-mpc --compare ppo td3 --video\n"
               "Extend         run --planner scripts/examples/gait.py\n"
               "Evaluate       push, benchmark, baseline, replay\n"
               "Learn          train, evaluate, plot\n"
               "Inspect        simulate, walk, fourier, bullet, check",
    )
    parser.add_argument("command", choices=["run", *COMMANDS])
    if not args or args[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    command = parser.parse_args(args[:1]).command
    options = {arg.partition("=")[0] for arg in args[1:]}
    if command == "replay" and "--surface" in options:
        parser.error("Use python -m scripts.replay METHOD --surface NAME for a saved crossing "
                     "or python -m src benchmark --method METHOD --surface NAME to score a walk")
    walking = options & {"--method", "--controller", "--planner", "--compare", "--surface"}
    if command == "run" or (command in ("benchmark", "replay") and walking):
        from src.commands.run import main as walk

        return walk(args[1:], mode=command)
    module = importlib.import_module(f"src.commands.{COMMANDS[command]}")
    if command == "evaluate":
        return module.main(evaluate=True, argv=args[1:])
    if command in ("simulate", "walk", "fourier"):
        mode = {"simulate": "numeric", "walk": "walking", "fourier": "fourier"}[command]
        return module.main(argv=args[1:], mode=mode)
    return module.main(argv=args[1:])
