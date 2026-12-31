"""Verify the saved paired field records and print the pass counts they contain."""

import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "data"
STUDY = RESULTS / "uneven-ground.json"
BOOLS = {"True": True, "False": False}


def require(condition: object, message: str) -> None:
    """Raise a verification error unless the condition holds."""
    if not condition:
        raise ValueError(message)


def load(path: Path) -> list[dict]:
    """Read CSV rows and convert exact CSV booleans."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    for row in rows:
        require(None not in row and None not in row.values(), f"{path.name} has a ragged row")
    return [{key: BOOLS.get(value, value) for key, value in row.items()} for row in rows]


def flag(row: dict, field: str) -> bool:
    """Return a measured boolean and reject any other value."""
    require(isinstance(row[field], bool), f"Malformed boolean {field}={row[field]!r}")
    return row[field]


def load_study() -> tuple[dict, dict]:
    """Check the complete Phase 4 crossing, faults and paired starts."""
    plan = json.loads(STUDY.read_text(encoding="utf-8"))
    rows = load(STUDY.with_suffix(".csv"))
    cases = {(row["label"], row["system"], int(row["layout"]), int(row["seed"])): row
             for row in rows}
    layouts = plan["surfaces"].values()
    expected = list(product(plan["variants"], plan["methods"], layouts, plan["resets"]))
    require(len(rows) == len(cases) == len(expected) and set(cases) == set(expected),
            "Phase 4 does not contain every planned case exactly once")
    for (_, system, layout, seed), row in cases.items():
        require(not row["fault"], f"Phase 4 fault in {system}, {layout}, {seed}")
        require(not flag(row, "contact_checked_pass") or flag(row, "traversal"),
                "Contact-checked success requires traversal")
    return plan, cases


def paired_counts(cases: dict, policies: list[str], label: str, field: str) -> dict:
    """Compare each policy against its own zero-action control."""
    starts = sorted({key[2:] for key in cases})
    counts = {}
    for policy in policies:
        counts[policy] = Counter(
            tuple(flag(cases[(label, system, *start)], field)
                  for system in (f"zero-{policy}", policy))
            for start in starts
        )
    return counts


def print_pairs(counts: dict, label: str, field: str) -> None:
    """Print matched outcomes for one gait and score."""
    counts["total"] = sum(counts.values(), Counter())
    print(f"\nRL pairs with {label} gait, {field}")
    print(f"{'Policy':<8}{'RL off':>8}{'RL on':>8}{'Wins':>6}{'Losses':>8}{'Net':>5}")
    for name, pairs in counts.items():
        size, both = sum(pairs.values()), pairs[True, True]
        wins, losses = pairs[False, True], pairs[True, False]
        off, on = f"{both + losses}/{size}", f"{both + wins}/{size}"
        print(f"{name:<8}{off:>8}{on:>8}{wins:>6}{losses:>8}{wins - losses:>+5}")


def qualification(plan: dict) -> tuple[list, list, list]:
    """Verify the complete Phase 1–3 case grids."""
    root = RESULTS
    flat = [json.loads(line) for line in (root / "flat-ground.jsonl").read_text().splitlines()]
    push = load(root / "push-recovery.csv")
    terrain = load(root / "terrain.csv")
    systems = [m for m in plan["methods"] if not m.startswith("zero-")]
    starts = (101, 102, 201, 202, 203, 204)
    flat_seeds = [2026120731, 2026120732, 2026120733, 2026120751, 2026120752, 2026120753]
    profiles = [f"{i / 4:g}" for i in range(4, 13)] + ["sweep"]
    require(Counter((r["method"], r["seed"], r["profile"]) for r in flat)
            == Counter(product(systems, flat_seeds, profiles)), "Incomplete flat grid")
    expected = Counter()
    for method, seed, side, phase in product(systems, starts, ["left", "right"], [.2, .7]):
        for direction in ("none", "left", "right"):
            force = 0 if direction == "none" else 100
            key = f"main|v2|s{seed}|{side}|p{phase}|{direction}|f{force}|d5|single"
            expected[method, key] += 1
    require(Counter((r["row"], r["key"]) for r in push) == expected, "Incomplete push grid")
    basic = ("flat", "rough", "slope", "stairs", "mixed")
    graded = ("field", "wave", "slope", "stairs", "blocks", "mixed")
    courses = list(product(["L0"], basic, starts)) + list(product(["A", "B"], graded, [301, 302]))
    require(Counter((r["method"], (r["profile"], r["family"], int(r["seed"]))) for r in terrain)
            == Counter(product(systems, courses)), "Incomplete terrain grid")
    return flat, push, terrain


def qualification_counts(flat: list, push: list, terrain: list) -> dict:
    """Count force pulses separately from matched zero-force controls."""
    counts = {}
    for name, group, key in (
        ("Fixed speeds", [r for r in flat if r["profile"] != "sweep"], "passed"),
        ("Speed sweeps", [r for r in flat if r["profile"] == "sweep"], "passed"),
        ("Lateral pulses", [r for r in push if "|f100|" in r["key"]], "matched_recovery"),
        ("Unforced controls", [r for r in push if "|f0|" in r["key"]], "stable"),
        ("Basic courses", [r for r in terrain if r["profile"] == "L0"], "traversal"),
        ("Intermediate courses", [r for r in terrain if r["profile"] != "L0"], "traversal"),
    ):
        passed = sum(flag(r, key) and (key != "matched_recovery" or flag(r, "stable"))
                     for r in group)
        counts[name] = passed, len(group)
    return counts


def traversal_counts(cases: dict, label: str, systems: list[str],
                     field: str = "traversal") -> tuple[int, int]:
    """Count every field start for the named controllers and gait."""
    rows = [row for key, row in cases.items() if key[0] == label and key[1] in systems]
    return sum(flag(row, field) for row in rows), len(rows)


def main() -> None:
    """Verify the field comparison and print its summary."""
    plan, cases = load_study()
    for name, (passed, total) in qualification_counts(*qualification(plan)).items():
        print(f"{name:<24}{passed}/{total}")
    print(f"Phase 4 field study     {len(cases)} records, complete crossing")
    systems = [name for name in plan["methods"] if not name.startswith("zero-")]
    for label in plan["variants"]:
        passed, total = traversal_counts(cases, label, systems)
        checked, _ = traversal_counts(cases, label, systems, "contact_checked_pass")
        print(f"  {label:<22}{passed}/{total} traversal, {checked}/{total} checked")
    policies = [name for name in systems if f"zero-{name}" in plan["methods"]]
    for field in ("traversal", "contact_checked_pass"):
        for label in plan["variants"]:
            print_pairs(paired_counts(cases, policies, label, field), label, field)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, csv.Error) as error:
        raise SystemExit(f"Verification failed. {type(error).__name__}: {error}") from error
