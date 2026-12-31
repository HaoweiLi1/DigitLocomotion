"""Replay one published field case and compare its traversal, contacts and heading (rad)."""

import argparse

import torch

from scripts.verify import flag, load_study
from src.commands.traversal import run_surface, surface_task
from src.walking import make_walker, method_config


@torch.inference_mode()
def main() -> None:
    """Replay one table row using the published field geometry and start."""
    plan, cases = load_study()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=[m for m in plan["methods"] if not m.startswith("zero-")])
    parser.add_argument("--rl-off", action="store_true")
    parser.add_argument("--surface", choices=plan["surfaces"], default="rough-b")
    parser.add_argument("--seed", type=int, choices=plan["resets"], default=plan["resets"][0])
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--at", type=float, metavar="SECONDS",
                        help="Print the first control sample at or after this time")
    args = parser.parse_args()
    if args.at is not None and not 0 < args.at <= 35:
        parser.error("Choose a time in the 35 s trial")
    gait = "original" if args.original else "optimized"
    system = "zero-" + args.system if args.rl_off else args.system
    if system not in plan["methods"]:
        parser.error("--rl-off requires an RL method")
    layout = plan["surfaces"][args.surface]
    record = cases[gait, system, layout, args.seed]
    task = surface_task(args.surface, args.seed)
    spec = method_config(args.system, "published" if args.original else "optimized")
    env, act = make_walker(spec, task, rl_off=args.rl_off)
    score = run_surface(env, act, at=args.at)["course"]
    passed, checked = score["traversal"], score["contact_checked_pass"]
    print(f"{system}  {gait}  {args.surface}  reset {args.seed}")
    print(f"Traversal {passed}  checked {checked}  failures {score['failures']}")
    print(f"Peak heading {score['heading_rad']:.9f} rad  "
          f"recorded {float(record['heading_rad']):.9f} rad")
    if passed != flag(record, "traversal") or checked != flag(record, "contact_checked_pass"):
        raise SystemExit("Replay outcome differs from the recorded case")
    if "|".join(score["failures"]) != record["failures"]:
        raise SystemExit("Replay failure reasons differ from the recorded case")


if __name__ == "__main__":
    main()
