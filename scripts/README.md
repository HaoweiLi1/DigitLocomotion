# Utilities

Start with [feedback.py](examples/feedback.py) for speed and heading control
or [gait.py](examples/gait.py) for ALIP-MPC foot placement. Both run through
the [walking CLI](../README.md#development).

Run commands from the repository root. [verify.py](verify.py) uses the Python
standard library. It counts 1,488 qualification trials and 288 field records, checks
case coverage, paired seeds and contact verdicts.
It reads recorded outcomes without simulating any motion.

```bash
python3 scripts/verify.py
```

## Run the locked TD3 controller

Use the [project environment](../install/README.md). The first command runs
the flat hold. The second pairs a 100 N leftward push with a zero-force control.

```bash
python -m src run --method td3 --speed 1 --seed 2026120731
python -m src push --method td3 --speed 2 --seeds 101 --forces 0 100 --record-velocity
```

## Replay one case

[replay.py](replay.py) rebuilds the surface from the [saved settings](../data/uneven-ground.json).
It compares the traversal verdict, contact check and failure reasons with the
recorded row and prints both peak heading errors.

```bash
python -m scripts.replay fourier-lip
python -m scripts.replay td3 --surface rough-a --rl-off
python -m scripts.replay td3 --surface rough-a
```

The first command shows the toe motor speed stop in the last film scene.
The next two keep gait, terrain and start fixed. TD3 reduces peak heading
error from 0.420 to 0.103 rad on `rough-a`. On `rough-b`, the default
surface shown in the film, the peak rises from 0.100 to 0.265 rad with TD3.

Use `--original` for the original gait. The default is the optimized gait.
A replay matches when it reproduces the recorded outcome, including failures.

## Rebuild the presentation

[figures.py](figures.py) reads the four result tables and [motion data](motion.py). [showcase.py](showcase.py)
renders the 80 [pose streams](../docs/media/README.md#source-data) without simulating new trials.
Use the project environment with FFmpeg and DejaVu Sans. On headless Linux with EGL,
run the following from the repository root with new output directories.

```bash
python -m scripts.figures outputs/figures
MUJOCO_GL=egl python -m scripts.showcase outputs/showcase
```

## Trace a heading error

Inspect the first heading violation in the [paired TD3 case](#replay-one-case).
`--at` prints the peak heading error so far, foot loads and action at the
first 50 Hz sample at or after the requested time. The replay continues to
the recorded endpoint.

```bash
python -m scripts.replay td3 --surface rough-a --rl-off --at 10.56
python -m scripts.replay td3 --surface rough-a --at 10.56
```

At **10.56 s**, the right foot carried the load in both walks. Only the walk
without TD3 had crossed the 0.20 rad heading limit.

| At the same control update | TD3 off | TD3 on |
| --- | ---: | ---: |
| Peak absolute heading error so far | 0.216 rad | 0.092 rad |
| Left foot normal force | 0 N | 0 N |
| Right foot normal force | 330 N | 430 N |

The [foot loads](../src/simulation/contacts.py) describe one instant. To see how the
controller adjusted the hips through the step, print `action[0]` and
`env.last_info["issued_hip_yaw_offset_rad"]` after each call to `env.step`.
The first is the normalized yaw request. The second gives the offsets in radians.

## Push utilities

For the separate push task, [cases.py](push-adaptation/cases.py) defines the
paired force grid. [dispatch.py](push-adaptation/dispatch.py) runs and resumes
batches. See [CLI commands](../src/commands/README.md) for single runs.
