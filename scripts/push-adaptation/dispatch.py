"""Run the Phase 2 push cases for frozen rows as resumable, timed `src push` invocations.

Inputs: a run directory, the frozen pipeline index and an optional subset of methods.
Outputs: `manifest.json` with the case settings, an append-only `ledger.jsonl` with one line per
attempt, raw push outputs under `<row>/<unit>/attempt-<n>/` and `cases.jsonl` with one outcome
per planned key. A rerun with the same arguments resumes: finished units are skipped and an
attempt directory without a ledger line counts as an interrupted, invalid attempt.

A fall before the push is a valid failure of every key of that unit (`before_onset`). Missed or
incomplete pulses, crashes and timeouts are invalid. Only missing or invalid keys are
retried once, each as a singleton in <unit>-retry-<index>/attempt-2/.
"""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from cases import CONTROLLERS, METHODS, development, plan, unit

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1")


def rows(names: list[str]) -> dict:
    """Resolve independent presets and their adapted stages from controller settings."""
    table = {}
    for name in names:
        if name in CONTROLLERS:
            table[name] = dict(args=["--pipeline", name], input=None)
            continue
        stage = "adapted_checkpoint" if name.endswith("-child") else "demo_checkpoint"
        learner = "ppo" if name == "zero" else name.removesuffix("-child")
        spec = json.loads((ROOT / "configs/controllers" / f"{learner}.json").read_text())
        path = spec.get(stage, spec["checkpoint"])
        args = ["--pipeline", "policy", "--checkpoint", path]
        if name == "zero":
            args.append("--zero-action")
        table[name] = dict(args=args, input=path)
    return table


def manifest(table: dict, units: list[dict], timeout_s: float) -> dict:
    """Save case settings for a resumed dispatch."""
    return dict(rows={k: v["args"] for k, v in table.items()}, timeout_s=timeout_s,
                units=[u["name"] for u in units])


def command(row: dict, spec: dict, output: Path, workers: int) -> list[str]:
    """Return the push invocation of one unit."""
    args = [sys.executable, "-m", "src", "push", *row["args"], "--speed", str(spec["speed"]),
            "--seeds", str(spec["seed"]), "--stance", spec["stance"], "--phases",
            *map(str, spec["phases"]), "--directions", *spec["directions"], "--forces",
            *map(str, spec["forces"]), "--duration-steps", str(spec["duration_steps"]),
            "--steady-seconds", "4", "--observe-seconds", "8", "--settling-band", "0.15",
            "--body", "base", "--workers", str(workers), "--output", str(output)]
    if spec["second_push"]:
        args += ["--second-push", spec["second_push"]]
    return args


def read_rows(directory: Path) -> list[dict]:
    """Read flushed rows, including those saved before a worker interruption."""
    path = directory / "results.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def classify(spec: dict, directory: Path, code: int | None, stderr: str) -> tuple[str, list]:
    """Classify one finished attempt and return its rows."""
    found = read_rows(directory)
    if code is None:
        return "timeout", found
    if code != 0 and "ended before the push:" in stderr and not found:
        return "before_onset", found
    if code in (0, 2) and len(found) == len(spec["keys"]):
        return ("invalid" if any(r["invalid"] for r in found) else "complete"), found
    return "error", found


def keyed(spec: dict, found: list[dict]) -> dict:
    """Attach the planned key to each result row."""
    from cases import case_key
    table = {}
    for row in found:
        key = case_key(spec, row["phase"], row["direction"], row["force_n"])
        if key not in spec["keys"] or key in table:
            raise ValueError(f"Unplanned or repeated case {key}")
        table[key] = row
    return table


def ledger(run: Path) -> list[dict]:
    """Read every recorded attempt."""
    path = run / "ledger.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def retry_cases(spec: dict, found: dict) -> list[dict]:
    """Keep every valid sibling, even when the invocation crashed or timed out."""
    retries = []
    grid = product(spec["directions"], spec["phases"], spec["forces"])
    for index, (direction, phase, force) in enumerate(grid):
        key = spec["keys"][index]
        if key in found and not found[key]["invalid"]:
            continue
        retry = unit(spec["block"], spec["seed"], spec["stance"], [phase], [direction],
                     [force], spec["speed"], spec["duration_steps"], spec["second_push"])
        retry["name"] = f"{spec['name']}-retry-{index}"
        retries.append(retry)
    return retries


def pending(run: Path, table: dict, units: list[dict]) -> list[tuple]:
    """Recover interrupted invocations and schedule only cases still eligible to run."""
    done = {(entry["row"], entry["unit"]): entry for entry in ledger(run)}
    jobs = []
    for name in table:
        queue = [(spec, 1) for spec in units]
        while queue:
            spec, index = queue.pop(0)
            directory = run / name / spec["name"] / f"attempt-{index}"
            entry = done.get((name, spec["name"]))
            if entry is None:
                path = Path(f"{directory}.pid")
                if not path.exists():
                    jobs.append((name, spec, index))
                    continue
                pid = int(path.read_text())
                if Path(f"/proc/{pid}").exists():
                    raise SystemExit(f"{path} is still running as process {pid}")
                entry = dict(row=name, unit=spec["name"], attempt=index,
                             status="interrupted", code=None, rows=len(read_rows(directory)),
                             recorded=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                append(run, entry)
            if index == 1 and entry["status"] not in ("complete", "before_onset"):
                found = keyed(spec, read_rows(directory))
                queue.extend((retry, 2) for retry in retry_cases(spec, found))
    return jobs


def append(run: Path, entry: dict) -> None:
    """Append one ledger line."""
    with (run / "ledger.jsonl").open("a") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")


def execute(run: Path, table: dict, units: list[dict], slots: int, timeout_s: float) -> None:
    """Run pending units with at most `slots` concurrent single-thread case workers."""
    jobs = pending(run, table, units)
    running = []
    print(f"{len(jobs)} pending units", flush=True)
    # SIGTERM unwinds like Ctrl-C, so the finally clause stops every case process group.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        schedule(run, table, jobs, running, slots, timeout_s)
    finally:
        for job in running:
            if job["process"].poll() is None:
                os.killpg(job["process"].pid, signal.SIGKILL)
                job["process"].wait()


def schedule(run: Path, table: dict, jobs: list, running: list, slots: int,
             timeout_s: float) -> None:
    """Start, time and classify unit attempts until none is pending."""
    while jobs or running:
        used = sum(job["workers"] for job in running)
        while jobs and used < slots:
            name, spec, index = jobs.pop(0)
            workers = min(len(spec["keys"]), slots - used)
            directory = run / name / spec["name"] / f"attempt-{index}"
            directory.parent.mkdir(parents=True, exist_ok=True)
            log = (directory.parent / f"attempt-{index}.stderr").open("w")
            process = subprocess.Popen(command(table[name], spec, directory, workers), cwd=ROOT,
                                       env=ENV, stdout=subprocess.DEVNULL, stderr=log,
                                       start_new_session=True)
            Path(f"{directory}.pid").write_text(f"{process.pid}\n")
            running.append(dict(name=name, spec=spec, index=index, directory=directory,
                                process=process, log=log, workers=workers,
                                started=time.time()))
            used += workers
        time.sleep(1.)
        for job in list(running):
            code = job["process"].poll()
            if code is None and time.time() - job["started"] < timeout_s:
                continue
            if code is None:
                os.killpg(job["process"].pid, signal.SIGKILL)
                job["process"].wait()
            job["log"].close()
            stderr = (job["directory"].parent / f"attempt-{job['index']}.stderr").read_text()
            status, found = classify(job["spec"], job["directory"], code, stderr)
            reason = None
            if status == "before_onset":
                reason = stderr.split("ended before the push:")[1].split("\n")[0].strip()
            append(run, dict(row=job["name"], unit=job["spec"]["name"], attempt=job["index"],
                             status=status, code=code, rows=len(found), reason=reason,
                             seconds=round(time.time() - job["started"], 1),
                             stderr_tail=stderr[-400:] if status in ("error", "timeout") else "",
                             recorded=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            print(job["name"], job["spec"]["name"], job["index"], status, flush=True)
            running.remove(job)
            if status not in ("complete", "before_onset") and job["index"] < 2:
                results = keyed(job["spec"], found)
                jobs.extend((job["name"], retry, 2) for retry in retry_cases(job["spec"], results))


def collect(run: Path, table: dict, units: list[dict]) -> dict:
    """Write one outcome per planned key: the first valid attempt, else the last invalid one."""
    entries = {(entry["row"], entry["unit"]): entry for entry in ledger(run)}
    counts = {}
    with (run / "cases.jsonl").open("w") as stream:
        for name in table:
            for spec in units:
                first = entries.get((name, spec["name"]))
                path = run / name / spec["name"] / "attempt-1"
                found = keyed(spec, read_rows(path)) if first else {}
                retries = {}
                if first and first["status"] != "before_onset":
                    retries = {r["keys"][0]: r for r in retry_cases(spec, found)}
                for key in spec["keys"]:
                    final, row = first, found.get(key)
                    if key in retries:
                        retry = retries[key]
                        entry = entries.get((name, retry["name"]))
                        if entry:
                            final = entry
                            path = run / name / retry["name"] / "attempt-2"
                            row = keyed(retry, read_rows(path)).get(key)
                    if final is None:
                        outcome = "unrun"
                    elif final["status"] == "before_onset":
                        outcome = "before_onset"
                    elif row is None:
                        outcome = "unresolved"
                    elif row["invalid"]:
                        outcome = "unresolved_" + row["status"]
                    else:
                        outcome = row["status"]
                    stable = bool(row and not row["invalid"] and row["stable_recovery"])
                    record = dict(row=name, key=key, block=spec["block"],
                                  unit=final["unit"] if final else spec["name"],
                                  attempt=final["attempt"] if final else None,
                                  attempts=final["attempt"] if final else 0,
                                  outcome=outcome, stable=stable,
                                  reason=final.get("reason") if final else None, result=row)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    counts[outcome] = counts.get(outcome, 0) + 1
    return counts


def main() -> int:
    """Pin inputs, run or resume the cases and write the case table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory under outputs/")
    parser.add_argument("--rows", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--development", action="store_true", help="Run 101–102 only")
    parser.add_argument("--slots", type=int, default=6, help="Concurrent case workers")
    parser.add_argument("--timeout", type=float, default=2400., help="Seconds per invocation")
    args = parser.parse_args()
    if not 1 <= args.slots <= 10:
        parser.error("Use 1-10 slots")
    units = development() if args.development else plan()
    table = rows(args.rows)
    pinned = manifest(table, units, args.timeout)
    path = args.run / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != pinned:
            changed = [k for k in pinned if saved.get(k) != pinned[k]]
            raise SystemExit(f"Inputs differ from the saved manifest: {changed}")
    else:
        args.run.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(pinned, indent=1) + "\n")
    execute(args.run, table, units, args.slots, args.timeout)
    counts = collect(args.run, table, units)
    print(json.dumps(counts), flush=True)
    return int(any(k.startswith(("unresolved", "unrun")) for k in counts))


if __name__ == "__main__":
    raise SystemExit(main())
