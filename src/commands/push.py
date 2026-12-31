"""Measure push recovery of a scheduled flat-ground pipeline with phase-timed force pulses."""

import argparse
from collections import deque
import json
import math
import multiprocessing
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np
import torch

from src.experiments import write_json
from src.commands.run import selection, walking_options
from src.walking import make_walker
from src.learning.perturbations import PhasedPush, PushedSteps, gait_phase
from src.paths import CONFIGS, ROOT
from src.provenance import capture_provenance

DIRECTIONS = {"forward": (1., 0., 0.), "backward": (-1., 0., 0.),
              "left": (0., 1., 0.), "right": (0., -1., 0.)}
CARDINAL = tuple(DIRECTIONS)
for longitudinal in ("forward", "backward"):
    for lateral in ("left", "right"):
        DIRECTIONS[f"{longitudinal}-{lateral}"] = (
            DIRECTIONS[longitudinal][0] / math.sqrt(2),
            DIRECTIONS[lateral][1] / math.sqrt(2),
            0.,
        )
NOMINAL_SECONDS = 3.0  # Unpushed walking before the push that sets the settling band.
SETTLE_MARGIN_M_S = 0.1  # Added to the unpushed peak velocity error to form the band.
SETTLED_SECONDS = 2.0  # A recovered run stays inside the band for this long at the end.


def recovery_status(pushed, info, observe_seconds, settled_since, second=None):
    """Classify delivery separately from physical failure and sustained recovery."""
    if pushed.start_s is None:
        return "before_onset" if info["terminated"] else "not_triggered"
    if info["terminated"]:
        return "terminated"
    events = (pushed, second) if second is not None else (pushed,)
    for event in events:
        if event.start_s is None:
            return "not_triggered"
        expected_s = event.push.duration_steps * event.env.control_dt
        if (event.end_s is None
                or abs(event.end_s - event.start_s - expected_s) > 1e-8
                or not np.allclose(event.impulse_world_ns,
                                   np.asarray(event.push.force_world_n) * expected_s,
                                   atol=1e-8, rtol=1e-9)):
            return "incomplete_pulse"
    t = info["simulation_time"]
    if t - events[-1].end_s < observe_seconds - 1e-9:
        return "short_observation"
    if settled_since is None or t - settled_since < SETTLED_SECONDS - 1e-9:
        return "not_settled"
    return "recovered"


def _posture_failures(heading_rad: float, lateral_m: float, tilt_rad: float) -> list[str]:
    """List violated peak limits without inferring the time order of crossings."""
    failures = []
    if not heading_rad <= .2:
        failures.append("heading")
    if not lateral_m <= .2:
        failures.append("lateral")
    if not tilt_rad <= math.radians(10):
        failures.append("tilt")
    return failures


def summarize(rows, forces, mass_kg, pulse_seconds):
    """Largest force each direction and phase recovers from on every seed, with all below it."""
    table = []
    seeds = {row["seed"] for row in rows}
    for direction, phase in sorted({(row["direction"], row["phase"]) for row in rows}):
        cell = [row for row in rows if (row["direction"], row["phase"]) == (direction, phase)]
        largest = 0.0
        for force in sorted(forces):
            group = [row for row in cell if row["force_n"] == force]
            if ({row["seed"] for row in group} != seeds or len(group) != len(seeds)
                    or not all(row["recovered"] for row in group)):
                break
            largest = force
        recovered = [row for row in cell if row["recovered"]]
        reasons = set()
        for row in cell:
            if not row["recovered"]:
                reasons.add(row["termination_reason"] or row.get("status", "not_settled"))
            elif row.get("stable_recovery") is False:
                reasons.update(_posture_failures(
                    row["peak_heading_rad"], row["peak_absolute_lateral_m"], row["peak_tilt_rad"]
                ))
        table.append(dict(
            direction=direction, phase=phase, largest_recovered_force_n=largest,
            largest_recovered_impulse_ns=largest * pulse_seconds,
            largest_recovered_velocity_change_m_s=largest * pulse_seconds / mass_kg,
            recovered_cases=len(recovered), cases=len(cell),
            stable_cases=sum(row.get("stable_recovery", False) for row in cell),
            invalid_cases=sum(row.get("invalid", False) for row in cell),
            failure_reasons=sorted(reasons),
        ))
    return table


def _fork_cases(run, cases, workers):
    """Fork from one pre-push state and detect exits even without a result."""
    def serve(case, writer):
        """Send one result before the child exits."""
        with writer:
            writer.send(run(case))

    context = multiprocessing.get_context("fork")
    pending = list(reversed(cases))
    active = {}
    try:
        while pending or active:
            while pending and len(active) < workers:
                case = pending.pop()
                reader, writer = context.Pipe(duplex=False)
                process = context.Process(target=serve, args=(case, writer), daemon=True)
                with writer:
                    process.start()
                active[reader] = process, case
            for reader in wait(active):
                process, case = active[reader]
                try:
                    row = reader.recv()
                except (EOFError, OSError) as exc:
                    process.join()
                    message = f"Push case {case} exited {process.exitcode} without a result"
                    raise RuntimeError(message) from exc
                process.join()
                reader.close()
                del active[reader]
                if process.exitcode:
                    raise RuntimeError(f"Push case {case} exited {process.exitcode}")
                yield row
    finally:
        for reader, (process, _) in active.items():
            reader.close()
            process.terminate()
            process.join()


def main(argv=None):
    """Evaluate frozen methods on single or paired pushes and save recovery records."""
    parser = argparse.ArgumentParser(prog="python -m src push", description=__doc__)
    walking_options(parser)
    parser.add_argument("--pipeline", choices=["alip-fb", "fourier-lip", "alip-pdpi",
                                               "alip-mpc", "policy"],
                        help="Use the training demo with an explicit policy or baseline")
    parser.add_argument("--checkpoint", type=Path, help="Frozen actor for --pipeline policy")
    parser.add_argument("--zero-action", action="store_true",
                        help="Policy pipeline: apply zero corrections instead of the actor")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--initial-velocity-noise", type=float, default=.02)
    parser.add_argument("--directions", nargs="+", choices=DIRECTIONS)
    parser.add_argument("--second-push", choices=("same", "opposite"),
                        help="Repeat at the next matching phase on the other support after release")
    parser.add_argument("--stance", choices=["left", "right"], default="left",
                        help="Support leg at the start of the push")
    parser.add_argument("--phases", type=float, nargs="+",
                        help="Step phases at which a push starts")
    parser.add_argument("--forces", type=float, nargs="+", default=[100.], help="Magnitudes, N")
    parser.add_argument("--duration-steps", type=int, default=5,
                        help="Control decisions for which the force holds")
    parser.add_argument("--body", default="base")
    parser.add_argument("--steady-seconds", type=float, default=4.0,
                        help="Delay from full command (from reset for standalone gaits), s")
    parser.add_argument("--observe-seconds", type=float, default=8.0,
                        help="Walking after the push ends")
    parser.add_argument("--settling-band", type=float, default=0.15,
                        help="Common filtered velocity error tolerance in m/s")
    parser.add_argument("--record-velocity", action="store_true",
                        help="Keep time and filtered world vx, vy from final release (s, m/s)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.pipeline and (args.method or args.controller or args.planner or args.rl_off
                          or args.preset != "published"):
        parser.error("Use --pipeline alone or select a walking method")
    if args.pipeline:
        args.preset = "demo"
        if args.pipeline != "policy":
            args.method = args.pipeline
    try:
        label, spec, files, planner = selection(parser, args)
    except ValueError as exc:
        parser.error(str(exc))
    standalone = isinstance(planner, type)
    if not args.directions:
        args.directions = list(CARDINAL) if args.pipeline else ["left"]
    if not args.phases:
        args.phases = [.2, .7] if args.pipeline else [.7]
    for grid in (args.forces, args.phases, args.seeds, args.directions):
        if len(grid) != len(set(grid)):
            parser.error("Duplicate grid entries are not allowed")
    if (not np.isfinite([*args.forces, args.steady_seconds, args.observe_seconds,
                         args.settling_band]).all() or args.settling_band <= 0):
        parser.error("Expected finite values and a positive settling band")
    if (args.output.exists() or args.workers < 1 or min(args.forces) < 0
            or args.steady_seconds < NOMINAL_SECONDS or args.observe_seconds < SETTLED_SECONDS):
        parser.error("Use a new output directory, nonnegative forces, at least 3 s of steady "
                     "walking and at least 2 s of observation")
    if (args.pipeline == "policy") != (args.checkpoint is not None) or (
            args.zero_action and args.pipeline != "policy"):
        parser.error("The policy pipeline takes --checkpoint; other pipelines take neither "
                     "--checkpoint nor --zero-action")
    if args.duration_steps < 1 or not all(0 <= phase < 1 for phase in args.phases):
        parser.error("Duration must be positive and phases must be in [0, 1)")
    protocol = "push-pair-v1" if args.second_push else "push-recovery-v2"
    torch.set_num_threads(1)
    if args.checkpoint:
        control = args.control_config or CONFIGS / "training/policy-schedule.json"
        settings = spec["control"] if args.control_config else json.loads(control.read_text())
        spec = dict(checkpoint=str(args.checkpoint.resolve()), control=settings)
        files = [args.checkpoint, control]
    base = dict(action_repeat=40, initial_velocity_noise=args.initial_velocity_noise)
    control_dt = base["action_repeat"] * 0.0005
    settle, slew = 0., 0.
    if not standalone:
        schedule = spec["control"]["speed_schedule"]
        settle = schedule["settle_s"]
        slew = max(args.speed - schedule["standing_start_limit_m_s"], 0.) / schedule[
            "acceleration_m_s2"]
    # Hold start, steady walking, two steps to meet the phase, the push and the observation.
    seconds = (settle + slew + args.steady_seconds + 1.0
               + args.duration_steps * control_dt + args.observe_seconds)
    if args.second_push:
        seconds += 1.0 + args.duration_steps * control_dt
    base.update(desired_velocity=[args.speed, 0.], max_steps=math.ceil(seconds / control_dt))
    cases = [(direction, phase, force) for direction in args.directions
             for phase in args.phases for force in args.forces]
    rows, effective = [], None
    print(f"Output: {args.output}")
    args.output.mkdir(parents=True)
    write_json(args.output / "config.json", dict(
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        protocol=protocol, lateral_termination_enabled=False,
        task=base, nominal_seconds=NOMINAL_SECONDS, settle_margin_m_s=SETTLE_MARGIN_M_S,
        settled_seconds=SETTLED_SECONDS,
    ))
    with torch.no_grad(), (args.output / "results.jsonl").open("x", buffering=1) as log:
        for seed in args.seeds:
            task = dict(base, seed=seed)
            env, policy = make_walker(spec, task, controller=args.controller, planner=planner,
                                      rl_off=args.zero_action or args.rl_off)
            env.lateral_boundary_m = math.inf
            if effective is None:
                effective = env.effective_configuration()
                write_json(args.output / "effective_config.json", effective)
                inputs = [env.physics.model_path, Path(env.physics.default_qpos_source),
                          *files,
                          *sorted((ROOT / "src/native").glob("*.so"))]
                write_json(args.output / "provenance.json", capture_provenance(inputs))
            env.physics.audit_contacts = True
            state = env.reset()
            errors = deque(maxlen=round(NOMINAL_SECONDS / control_dt))
            while True:
                state, _, done = env.step(policy(state))
                info = env.last_info
                if done:
                    break
                errors.append(math.hypot(info["filtered_velocity"][0] - args.speed,
                                         info["filtered_velocity"][1]))
                start = (settle,) if standalone else env.hold_start
                if start and info["simulation_time"] >= start[0] + args.steady_seconds:
                    break
            legacy_band = None if done else max(errors) + SETTLE_MARGIN_M_S
            band = args.settling_band
            start = dict(time_s=info["simulation_time"], lateral_m=info["lateral_offset"],
                         work_j=info["positive_joint_work_j"],
                         braking_steps=info["speed_braking_steps"],
                         physics_steps=info["physics_steps"],
                         saturation_steps=info.get("reach_saturation_steps"))

            def run(case, state=state):
                direction, phase, force = case
                pushed = PushedSteps(env, PhasedPush(
                    after_s=start["time_s"], stance=-1 if args.stance == "left" else 1,
                    phase=phase, duration_steps=args.duration_steps,
                    force_world_n=tuple(force * x for x in DIRECTIONS[direction]),
                    body=args.body,
                ))
                second = None
                if args.second_push:
                    sign = 1 if args.second_push == "same" else -1
                    second = PushedSteps(env, PhasedPush(
                        after_s=start["time_s"], stance=-pushed.push.stance,
                        phase=phase, duration_steps=args.duration_steps,
                        force_world_n=tuple(sign * x for x in pushed.push.force_world_n),
                        body=args.body,
                    ))
                final = second or pushed
                peak = dict(tilt=0., lateral=0., heading=0., error=0., absolute_y=0.)
                settled_since = None
                legacy_outside = None
                velocity = []
                info = env.last_info
                t = info["simulation_time"]
                done = env.termination
                while not done:
                    active = final if pushed.end_s is not None else pushed
                    if second is not None and active is pushed:
                        # Preserve the crossing into the first decision after release.
                        second.previous = (env.stance, gait_phase(env))
                    state, _, done = active.step(policy(state))
                    info = env.last_info
                    t = info["simulation_time"]
                    if pushed.start_s is None:
                        continue
                    error = math.hypot(info["filtered_velocity"][0] - args.speed,
                                       info["filtered_velocity"][1])
                    peak.update(
                        tilt=max(peak["tilt"], env.decision_peak_tilt),
                        absolute_y=max(peak["absolute_y"], env.decision_peak_lateral),
                        lateral=max(peak["lateral"],
                                    abs(info["lateral_offset"] - pushed.start_lateral_m)),
                        heading=max(peak["heading"], env.decision_peak_yaw),
                        error=max(peak["error"], error),
                    )
                    if final.end_s is not None:
                        if args.record_velocity:
                            velocity.append([t, *info["filtered_velocity"]])
                        if error > legacy_band:
                            legacy_outside = t
                        if error > band:
                            settled_since = None
                        elif settled_since is None:
                            settled_since = t
                        if t >= final.end_s + args.observe_seconds - 1e-9:
                            break
                status = recovery_status(
                    pushed, info, args.observe_seconds, settled_since, second
                )
                settled = status == "recovered"
                invalid = status in {"not_triggered", "incomplete_pulse", "short_observation"}
                stable = settled and not _posture_failures(
                    peak["heading"], peak["absolute_y"], peak["tilt"]
                )
                pair = {}
                if second is not None:
                    pair["second_push"] = dict(
                        direction=args.second_push, stance=second.push.stance,
                        start_s=second.start_s, start_phase=second.start_phase,
                        end_s=second.end_s, impulse_world_ns=second.impulse_world_ns.tolist(),
                    )
                if pushed.start_s is None:
                    peak = dict.fromkeys(peak)
                audit = env.contact_report()
                return dict(
                    **({"release_velocity": velocity} if args.record_velocity else {}),
                    **pair, seed=seed, direction=direction, phase=phase, force_n=force,
                    contact_audit=audit, contact_checked_pass=stable and audit["collision_free"],
                    push_start_s=pushed.start_s, push_start_phase=pushed.start_phase,
                    push_end_s=pushed.end_s,
                    impulse_world_ns=pushed.impulse_world_ns.tolist(),
                    termination_reason=info["termination_reason"] if info["terminated"] else None,
                    control_failure=info["control_failure"],
                    end_s=t, recovered=settled, stable_recovery=stable,
                    status=status, invalid=invalid,
                    legacy_band_m_s=legacy_band,
                    legacy_speed_recovery=(
                        not invalid and not info["terminated"]
                        and (legacy_outside is None or t - legacy_outside >= SETTLED_SECONDS - 1e-9)
                    ),
                    peak_absolute_lateral_m=peak["absolute_y"],
                    peak_motor_speed_rad_s=info["peak_motor_speed_rad_s"],
                    applied_torque_limit_fraction=info["applied_torque_limit_fraction"],
                    recovery_seconds=(
                        settled_since - final.end_s if settled else None
                    ),
                    settling_band_m_s=band, peak_velocity_error_m_s=peak["error"],
                    peak_tilt_rad=peak["tilt"], peak_lateral_excursion_m=peak["lateral"],
                    peak_heading_rad=peak["heading"],
                    final_lateral_offset_m=info["lateral_offset"],
                    positive_joint_work_j=info["positive_joint_work_j"] - start["work_j"],
                    braking_step_fraction=(
                        (info["speed_braking_steps"] - start["braking_steps"])
                        / max(1, info["physics_steps"] - start["physics_steps"])
                    ),
                    reach_saturation_steps=(
                        None if start["saturation_steps"] is None
                        else info["reach_saturation_steps"] - start["saturation_steps"]
                    ),
                )

            # A shared startup failure applies to every case for this seed.
            results = map(run, cases) if done else _fork_cases(run, cases, args.workers)
            for row in results:
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
    pulse_seconds = args.duration_steps * control_dt
    write_json(args.output / "summary.json", dict(
        **({"second_push": args.second_push} if args.second_push else {}),
        pipeline=args.pipeline or label, zero_action=args.zero_action or args.rl_off,
        speed_m_s=args.speed,
        seeds=args.seeds, stance=args.stance, body=args.body, pulse_seconds=pulse_seconds,
        protocol=protocol, settling_band_m_s=args.settling_band,
        invalid_cases=sum(r["invalid"] for r in rows),
        stable_cases=sum(r["stable_recovery"] for r in rows),
        mass_kg=env.mass_kg, cases=len(rows),
        cells=summarize(rows, args.forces, env.mass_kg, pulse_seconds),
    ))
    return 2 if any(row["invalid"] for row in rows) else 0


class RecoveryWindow:
    """One timed world-force event, with measurements frozen eight seconds after release."""

    def __init__(self, env, event: dict, traversal=None) -> None:
        """Use the scheduled gait clock and a loaded surface or full-command trigger."""
        self.env = env
        self.spec = event
        self.traversal = traversal
        self.previous = (env.stance, gait_phase(env))
        self.pulse = None
        self.onset = None
        self.settled_since = None
        self.observed = False
        self.status = None
        self.surfaces = set()
        self.peaks = np.zeros(3)
        self.error_peak = 0.
        self.expired = False

    def _arm_time(self) -> float | None:
        """Return the first required load or the end of four seconds of steady walking."""
        if self.traversal is not None:
            times = [c["t"] for c in self.traversal.contacts.values()
                     if c["zone"] == self.spec["surface"]]
            return min(times) if times else None
        return self.env.hold_start[0] + 4. if self.env.hold_start else None

    def step(self, action: np.ndarray) -> tuple:
        """Deliver the pulse and measure the recovery window even on early termination."""
        env = self.env
        data = env.physics.d
        if self.observed:
            return env.step(action)
        clock = (env.stance, gait_phase(env))
        t = float(data.time)
        if self.pulse is None:
            after = self._arm_time()
            if after is not None and t >= after - 1e-9:
                self.pulse = PushedSteps(env, PhasedPush(
                    after, self.spec["stance"], self.spec["phase"], self.spec["steps"],
                    tuple(self.spec["force"]),
                ))
                self.pulse.previous = self.previous
        self.previous = clock
        if self.pulse is None:
            return env.step(action)
        pulse = self.pulse
        x = float(data.qpos[0])
        surface = None
        if self.traversal is not None and pulse.start_s is None:
            surface = self.traversal.support.get(0 if clock[0] == -1 else 1)
            if t > pulse.push.after_s + 1. + 1e-9:
                self.expired = True
                return env.step(action)
            if (surface is None or surface["zone"] != self.spec["surface"]
                    or not math.isclose(surface["t"], t, rel_tol=0., abs_tol=1e-9)):
                pulse.previous = clock
                return env.step(action)
        result = pulse.step(action)
        if pulse.start_s is None:
            return result
        if self.onset is None:
            self.onset = dict(x=x, time_s=t, phase=clock[1], stance=clock[0], contact=surface)
        info = env.last_info
        now = float(data.time)
        error = math.hypot(info["filtered_velocity"][0] - self.spec["speed"],
                           info["filtered_velocity"][1])
        if not math.isfinite(error):
            raise ValueError("Nonfinite recovery velocity error")
        self.error_peak = max(self.error_peak, error)
        self.peaks = np.maximum(self.peaks, [env.decision_peak_yaw, env.decision_peak_lateral,
                                             env.decision_peak_tilt])
        if pulse.end_s is not None:
            if error > .15:
                self.settled_since = None
            elif self.settled_since is None:
                self.settled_since = now
            elapsed = now - pulse.end_s
            if self.traversal is not None and elapsed >= 6. - 1e-9:
                for load in self.traversal.support.values():
                    if load["t"] >= now - env.control_dt - 1e-9:
                        self.surfaces.add(load["zone"])
            if elapsed >= 8. - 1e-9:
                self.observed = True
                self.status = recovery_status(pulse, info, 8., self.settled_since)
                if self.status in ("incomplete_pulse", "short_observation"):
                    raise ValueError(f"Invalid delivery: {self.status}")
        return result

    def score(self, info: dict) -> dict:
        """Return delivery, settling, stability and partial-window evidence in SI units."""
        pulse = self.pulse
        status = self.status
        if status is None:
            if info["terminated"]:
                status = "terminated" if self.onset else "before_onset"
            elif self.traversal or info.get("truncated"):
                status = "short_observation" if self.onset else "not_triggered"
            else:
                raise ValueError("Unfinished flat push evaluation")
        duration = pulse.end_s - pulse.start_s if self.onset else None
        delivery = "before_onset"
        if self.onset:
            expected = self.spec["steps"] * self.env.control_dt
            delivery = "full" if abs(duration - expected) <= 1e-8 else "partial"
            if delivery == "partial" and not info["terminated"]:
                if not info.get("truncated"):
                    raise ValueError("Incomplete pulse without physical termination")
                status = "incomplete_pulse"
            if not np.allclose(pulse.impulse_world_ns, np.array(self.spec["force"]) * duration,
                               atol=1e-8, rtol=1e-9):
                raise ValueError("Applied impulse differs from the timed world force")
        complete = self.observed and status in ("recovered", "not_settled")
        failures = [] if status == "recovered" else [status]
        if self.onset:
            failures.extend(_posture_failures(*self.peaks))
        return dict(status=status, onset=self.onset, armed_s=self._arm_time(),
                    crossing_timeout=self.expired, delivery=delivery, duration_s=duration,
                    release_s=pulse.end_s if self.onset else None,
                    impulse_ns=pulse.impulse_world_ns.tolist() if self.onset else None,
                    push_peaks=self.peaks.tolist() if self.onset else None,
                    heading_margin_rad=.2 - float(self.peaks[0]) if complete else None,
                    max_velocity_error=self.error_peak if self.onset else None,
                    recovered=status == "recovered", stable_recovery=not failures,
                    recovery_s=(self.settled_since - pulse.end_s if status == "recovered"
                                else None), recovery_failures=failures,
                    final_surfaces=sorted(self.surfaces), full_window=complete)
