# Command Layer

[← Package](../README.md) · [Run guide](../../docs/flat-ground.md) · [Training](../../docs/training.md)

Commands parse options, construct library components and save reports. Dispatch lives in
[cli.py](../cli.py).

| File | Public command / role |
| :--- | :--- |
| [run.py](run.py) | Choose a preset or load a Python controller or planner |
| [simulate.py](simulate.py) | `simulate` for standing; `walk` for ALIP; `fourier` for Fourier walking |
| [bullet.py](bullet.py) | `bullet` model and passive-dynamics checks |
| [baseline.py](baseline.py) | `baseline` for ALIP/Fourier feedback, PDPI and MPC |
| [train.py](train.py) | `train` and frozen-policy `evaluate` |
| [push.py](push.py) | Phase-timed force pulses and recovery measurements |
| [traversal.py](traversal.py) | Shared course scorer: collision heights, loaded sections, exit and dwell |
| [benchmark.py](benchmark.py) | Multi-seed frozen comparisons with [held-out checks](../../docs/training.md#benchmark-checks) |
| [replay.py](replay.py) | Simulation replay and video recording |
| [check.py](check.py) | Native/Python tests and integration workflows |
| [plot.py](plot.py) | Figures from saved runs |

## Push recovery

`push --method td3` applies a 100 N leftward pulse at phase 0.7 on left
support. It waits four seconds after reaching the requested speed.
Foot placement plugins keep that timing. Only standalone `Gait` classes
count `--steady-seconds` from reset. Include zero in `--forces` to check the undisturbed motion.
The legacy `--pipeline` option selects the training demo and defaults to
four directions and phases 0.2 and 0.7.

`push-recovery-v2` requires the requested impulse and duration, a full observation after
the pulse (default 8 s) and a continuous final 2 s within the common filtered planar velocity
error band (`--settling-band`, default 0.15 m/s). The gait clock is sampled at the policy
rate. `stable_recovery` also requires physics-step peaks from the pulse through observation
within 0.2 rad heading error, 0.2 m absolute lateral offset and 10° tilt. The lateral stop is
disabled during this benchmark. `legacy_speed_recovery` retains the historical adaptive
band for comparison. A physical termination before the first phase crossing counts as
`before_onset`, even if other trials in the same invocation finish.
If a seed fails during startup, every planned push for that seed gets a
`before_onset` row with the stop reason and null push peaks. Other seeds continue.
A worker exit without a result stops the command and identifies the failed case.
Completed rows stay in the log. The Phase 2 dispatcher repeats only missing or invalid keys once.
Missed pulses, incomplete nonterminal pulses and short observations produce invalid rows and exit code 2.
With `--record-velocity`, each row also contains `release_velocity` samples
`[time_s, vx_m_s, vy_m_s]` at the policy rate from final release through observation.
These are the same filtered world velocities used by the online settling test.
In each summary cell, `largest_recovered_force_n` measures velocity recovery.
`failure_reasons` includes posture violations for cases that recovered velocity but
missed stable recovery. Peak values do not establish which limit was crossed first.

The four cardinal directions remain the default. Add `forward-left`, `forward-right`,
`backward-left` or `backward-right` explicitly for world-frame diagonals. The supplied
force is the vector magnitude in N. The optional `--second-push same|opposite` selects
`push-pair-v1`. It repeats the same magnitude and duration at the first crossing of the
requested phase on the other support after release. Do not wait for recovery between pushes.
The top-level impulse and timing describe the first event, and `second_push` records the
second event (stance −1 left, +1 right). Summary force and impulse are per pulse.
Both deliveries must be complete. Peak posture spans the first onset through observation,
including the gap. Dwell, observation and recovery time start from the second release.
Termination after the first onset counts as a physical failure even if the second never starts.

`RecoveryWindow` tracks signed world-frame pulses and matched zero events. A flat
event arms on the first decision at or after 4 s of steady walking (1e-9 s
tolerance) and can fire on a phase crossing at that decision. A terrain event
fires only if the scheduled stance foot loaded the target section on the physics
tick that just finished. A crossing without that load is skipped. If the sole loads
the apron and the target section on the same tick, the section takes precedence.
A missed one-second crossing is `not_triggered`, or `before_onset` if the run
terminates physically. Its delivery label is `before_onset` in both cases.
A full pulse without 8 s of observation or termination is `short_observation`.
At an explicit time limit, flat and terrain runs fail as `not_triggered`,
`short_observation` or, after a partial pulse, `incomplete_pulse`.
The scorer distinguishes a partial delivered impulse from a full pulse with
incomplete observation. Only a complete window has a recovery heading margin.
Scoring rejects nonfinite recovery or exit speeds and requires three finite,
nonnegative traversal peaks. Replay historical results at their recorded revision.

## Failure playback

`python -m src replay` stops scoring each panel at its first termination and keeps
rendering on the shared clock. After a lateral or heading crossing the controller
finishes the interrupted action and replans at the original cadence. A fall, infeasible
command or rejected drive speed ends powered control. The simulation then continues
at zero drive torque, including when this happens during unscored motion. The label
retains the first failure. `--continue-after-failure` forces passive motion from that
first failure for comparison with the older mode. Use `--terrain-config` with a
geometry JSON object and terrain-capable scheduled controllers for course playback.

The frozen episode remains in `report.json`. Each panel stores later positions and
control modes separately in `traces.json` under `post_failure_samples`. This is a
visual diagnostic. Archive edits made from poses alone cannot reconstruct controller
state or motion beyond their last sample. Regenerate them from the original inputs.

## Scored terrain comparison

Use [`benchmark --surface`](../../README.md#score-a-crossing) to apply the
published traversal and contact checks to a Python extension or a named
method. Choose the same preset on both sides of the comparison. The default
is `published`. Use `--preset optimized` for the tuned gaits. The scorer
records peak heading, lateral offset and tilt at the physics rate, and
stops at the first completed exit hold, physical stop or 35-second limit.
A normal `run --terrain-config` follows the requested duration without
applying the traversal score.

## Find options

```bash
python -m src --help
python -m src run --help
python -m src baseline --help
python -m src evaluate --help
python -m src replay --help
```

[Named methods and Python extensions](../../README.md#development) accept the
options listed by `run --help`. With those inputs `benchmark` runs a single
comparison and `replay` records a video. For a multi-seed evaluation of
checkpoint files, see [benchmark checks](../../docs/training.md#benchmark-checks).

`run` saves the task and applied settings in `config.json` and `effective_config.json`.
Video runs write `comparison.mp4`, `comparison.png` and `traces.json`. Both commands write `report.json` and `provenance.json`.
For a [custom course](../../configs/terrain/README.md#custom-lane), keep the height grid
beside its JSON file or specify its relative path there.
