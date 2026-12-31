<div align="center">

# DigitLocomotion · PyBullet

**Walking, balance and joint control on a simulated Digit robot**

[Quick Start](#quick-start) · [Gait Settings](#gait-settings) · [Demos](#demos) · [Torque Replay](#torque-replay) · [Development](#development)

<a href="docs/media/README.md"><img src="docs/media/walking.gif" width="49%" alt="Walking with the motors on"></a>
<a href="docs/media/README.md"><img src="docs/media/standing.gif" width="49%" alt="Standing with the motors on"></a>

[▶ Watch all six demos · 51 s · 720p](docs/media/README.md) &nbsp; · &nbsp; [Validation results](docs/validation/results.json)

</div>

Digit uses torso feedback and 12 leg motors to balance on level ground.
The torso moves freely, and only the feet touch the ground.

| Demo | Recorded motion | Peak tilt |
| --- | --- | ---: |
| Walking · 11 s | 8 alternating steps, 0.893 m forward | 2.40° |
| Standing · 8 s | Under 1 mm of motion on each horizontal axis in the last 2 s | 1.59° |

For speed tracking, push recovery and uneven terrain, see the [MuJoCo platform](https://github.com/HaoweiLi1/DigitLocomotion/tree/main).

## Quick Start

```bash
git clone --branch pybullet-base --single-branch https://github.com/HaoweiLi1/DigitLocomotion.git DigitPyBullet
cd DigitPyBullet
conda env create -f environment.yml
conda activate digit_pybullet
python -m digit_sim --scenario walk --duration 11
python -m digit_sim --scenario stand --duration 8
```

- **Watch live** with `--gui --realtime`. Omit both flags to run headless.
- **Inspect a run** in `data/walk/`. Open `summary.json` for distance and peak tilt or `telemetry.csv` for joint states and foot loads.
- **Repeat the walk** to create `data/walk-2/` or set a new path with `--output`.

## Gait Settings

```bash
python -m digit_sim --scenario walk --duration 11 --step-length 0.12 --step-time 1.25 --step-height 0.06
```

| Option | Default | Walking target |
| --- | ---: | --- |
| `--step-length` | 0.12 m | Forward distance per step |
| `--step-time` | 1.25 s | Time between steps |
| `--step-height` | 0.06 m | Peak lift of the swing foot |

The walk starts with 1 s of standing. Compare the targets in `summary.json` with the foot positions and loads in `telemetry.csv`.

## Demos

**Fall and drop tests.** With the motors off, Digit falls under gravity in both demos.

<a href="docs/media/README.md"><img src="docs/media/uncontrolled-release.gif" width="49%" alt="Fall test with motors off, starting from the standing pose"></a>
<a href="docs/media/README.md"><img src="docs/media/drop-contact.gif" width="49%" alt="Drop test with motors off, showing ground contact"></a>

| Scenario | Setup | What to watch |
| --- | --- | --- |
| `release` · 6 s | Motors off | Digit starts in the standing pose and falls as the legs buckle. |
| `drop` · 6 s | Motors off | Base origin at 1.35 m, torso centre of mass at 1.609 m. First contact at 0.293 s. |
| `viewer --orbit` · 8 s | Fixed pose | The camera orbits Digit. |
| `pd --trajectory sine` · 12 s | Fixed base | The hips and knees track sinusoidal targets. |

To record any demo, install FFmpeg and add `--record`.

```bash
python -m digit_sim --scenario drop --duration 6 --record data/drop.mp4
```

## Torque Replay

Record a fixed-base PD run, then replay its torque commands with feedback disabled.

```bash
python -m digit_sim --scenario pd --trajectory sine --duration 12 --output data/pd
python -m digit_sim --scenario replay --input data/pd/telemetry.csv --output data/replay
```

Use a fresh `pd` log from this branch. The recorded replay matched all 12 joint angles and velocities at every sample.

| CSV columns | Meaning |
| --- | --- |
| `time_s`, `base_*_m` | Simulation time (s) and base centre of mass in world coordinates (m) |
| `q_*`, `qd_*`, `target_*` | Joint angle (rad), velocity (rad/s) and target angle (rad) |
| `tau_*` | PD commands (N·m) for replay. Walking and standing log measured torque from the previous step. |
| `ground_contacts`, `min_contact_distance_m` | Contact count and minimum signed distance (m) |

## Development

By default, PyBullet runs at 2 kHz and the balance controller updates joint targets at 1 kHz.

| File | Where to make changes |
| --- | --- |
| [balance.py](digit_sim/balance.py) | `Gait.foot_motion` sets the swing path. `Gait.target` adjusts posture. |
| [simulation.py](digit_sim/simulation.py) | `DigitSimulation.reference` sets fixed-base targets. `pd_torque` applies gains and torque limits. |
| [cli.py](digit_sim/cli.py) | `parse_args` defines options. `main` logs each step. `render` draws video frames. |
| [record_demos.py](scripts/record_demos.py) | `CLIPS` lists scenarios, durations and recording options. |

### Model and control

| Property | Setting |
| --- | --- |
| [Digit URDF](model/urdf/digit-v3/digit-v3-armfixed.urdf) | 42 joints and 6 [closed loops](docs/closed-loop-constraints.pdf) |
| Motor order | Left leg, then right. Hip roll, yaw, pitch, knee, toe A, toe B. |
| Fixed-base PD (`pd` only) | `--kp` and `--kd` for hips and knees. `TOE_KP` and `TOE_KD` for toes. |
| [Digit XML](model/xml/digit-v3.xml) | Shin and heel stiffness. Motor limits use gear ratio × control range, rounded down. |
| Damping and friction | Spring damping 8 N·m·s/rad. Foot and floor friction coefficients 1.0. |

### Record and validate

With FFmpeg and ffprobe installed, run `python scripts/record_demos.py`.
It writes six clips, previews and a [validation report](docs/validation/results.json) to `data/demos/`.
Use `--output` to choose another directory.

[validate_demos.py](scripts/validate_demos.py) checks balance, foot support, forward motion, contact and torque replay.
