# Simulation data and results

[Project](../README.md) · [Watch the trials](../docs/media/README.md) · [Verify the tables](../scripts/README.md)

[Initial states](initial_states/README.md) supply the reset poses used by the simulator.
The tables below contain the recorded trials. New runs write to `outputs/` or `runs/`.

## Traversal criteria

Digit has 35 seconds to finish. The [course scorer](../src/commands/traversal.py)
checks three conditions.

- Each section must register more than 1 N of foot load. Both feet must
  make loaded contact somewhere on the course.
- The pelvis and both feet must stay beyond the exit for three continuous
  seconds at a mean forward speed of 1 ± 0.15 m/s.
- Throughout the walk, heading error must stay within 0.20 rad, lateral
  displacement within 0.20 m and tilt within 10°. Pelvis height must stay
  between 0.8 and 1.2 m above the local ground.

## Phases 1–3 · Locked release

The default `published` preset uses the same [controller settings](../configs/controllers)
for all three tasks. This is also the original gait in the Phase 4 comparison.

| Data | Trials per method | What is recorded |
| --- | ---: | --- |
| [Flat](flat-ground.jsonl) | 54 holds + 6 sweeps | Six starts, nine fixed commands, one 1 → 3 → 1 m/s sweep per start |
| [Push](push-recovery.csv) | 48 forced + 24 controls | Six starts, two stance legs, phases 0.2 and 0.7, two directions or no force |
| [Terrain](terrain.csv) | 30 basic + 24 intermediate | Basic rough ground, slopes, stairs, mixed and virtual flat on six starts. A and B use six families and two starts each. |

The 1,488 trials include 192 no-force controls. The optimized gaits were
evaluated separately on uneven ground.

### Foot contact

A separate [Fourier-LIP check](foot-contacts.csv) at the locked settings
measured inter-foot normal force above 1 N before 6 s on 18 of 24 intermediate trials.
Three also had contact after 6 s. These impacts do not count as ground support.
The traversal score allows foot-to-foot contact.

## Phase 4 · Uneven ground at 1 m/s

Each controller walked over six randomly generated patches of uneven ground.
Every patch measured 4 m by 2 m, with up to 6 cm of relief. We ran each
controller twice per patch with different initial velocity perturbations. The [main table](../README.md#gait-tuning-and-rl-on-uneven-ground)
compares the eight controllers with their original and optimized gaits.

The [case table](uneven-ground.csv) also includes the four hybrid
controllers with their learned corrections disabled. This gives 144 trials
per gait setting and 288 in total. The zero-action trials are separate from
the primary score of 96 trials per setting.

## Gait changes

The optimized nominal step width is 20 cm for ALIP-FB, ALIP-PDPI, PPO and SAC,
21.5 cm for ALIP-MPC, DDPG and TD3, and 23 cm for Fourier-LIP. PPO and SAC use
a 0.25 s step period and 0.31 m/s speed feedforward. Fourier-LIP uses a
14 cm minimum width, a 55 Nm yaw limit, a −0.008 rad support-knee offset and
10 ms of touchdown extension. No terrain-dependent selection or retraining occurs.

![Traversals and mean peak heading error before and after tuning](../docs/media/gaits.png)

Each point summarizes 12 trials. The right panel averages the largest
absolute heading error in each trial, including trials that ended early.

## Seven misses

Four trials exceeded the 0.20 rad heading limit. Three stopped at the toe
motor speed limit of 11.5 rad/s. The last scene of the [video](../docs/media/README.md)
shows four of the seven failures on the same stretch of ground. All eight
controllers passed there on the second start.

| Controller | First limit exceeded | Recorded value | In the last scene |
| --- | --- | ---: | :---: |
| ALIP-FB | Heading | 0.2343 rad | Yes |
| Fourier-LIP | Left toe B | −11.5569 rad/s | Yes |
| PPO | Heading | 0.200854 rad | Yes |
| TD3 | Heading | 0.2647 rad | Yes |
| ALIP-PDPI | Heading | 0.3432 rad | No |
| Fourier-LIP | Right toe A | −12.0867 rad/s | No |
| Fourier-LIP | Right toe B | 11.6292 rad/s | No |

The optimized gaits passed 42/48 trials on the first start and 47/48
on the second. All 89 passed the additional contact check, compared with 63
of the original 67. With this check, the four optimized hybrid controllers
passed 41/48 trials with RL off and 46/48 with RL on.

## Reading the data

Run `python3 scripts/verify.py` at the repository root to check case coverage,
layout and reset seeds, and recorded flags. The `label` column identifies
the `original` and `optimized` gaits. Each `zero-*` row shares its policy's controller settings.
`traversal` reports the course gate. `contact_checked_pass` additionally
requires the unexpected-contact check. Empty violation fields denote no violation.

In the [CSV](uneven-ground.csv), `layout` is the random seed that generates
the surface and `seed` determines the initial velocity perturbation. The [trial settings](uneven-ground.json)
list surface names, seeds, entry distance and methods. Verification reads the recorded
outcomes. [Replay a single case](../scripts/README.md#replay-one-case) to check its outcome in MuJoCo.
The Phase 4 totals exclude the separately reported Phase 1–3 trials.
