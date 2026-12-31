<div align="center">

# DigitLocomotion

**An extensible MuJoCo research platform for bipedal locomotion control**

[Quick Start](#quick-start) · [Results](#simulation-results) · [Development](#development) · [Controller Guide](docs/architecture.md) · [Robot Model](models/digit/README.md) · [PyBullet demos](https://github.com/HaoweiLi1/DigitLocomotion/tree/pybullet-base)

[![Eight controllers walking, recovering from a push and climbing stairs](docs/media/overview.gif)](docs/media/README.md)

[▶ Watch full video · 61 s · 1080p](docs/media/README.md) &nbsp; · &nbsp; *Blue · Control &nbsp; / &nbsp; Orange · Control + RL*

</div>

## Overview

**DigitLocomotion** lets you develop a walking controller and compare it with
eight built-in methods on the same [Digit model](models/digit/README.md).
Give the robot a speed command, push it mid-stride or design a
[course](configs/terrain/README.md#custom-lane) from a grid of measured heights.

Digit walks with its arms fixed. The simulation updates the gait and joint
control at 2 kHz. Four controllers also use a learned policy at 50 Hz.

| What do you want to change? | Start here | What you supply |
| --- | --- | --- |
| Speed and heading feedback | [feedback.py](scripts/examples/feedback.py) | A forward speed offset and a hip yaw correction |
| ALIP-MPC foot placement | [gait.py](scripts/examples/gait.py) | The next landing relative to the stance foot |
| The full leg trajectory (advanced) | [Gait](docs/interfaces.md#gait-class) | Joint targets, stance and step timing |
| A learned policy | [Training guide](docs/training.md) | A residual policy for the ALIP gait |
| The terrain | [Custom lane](configs/terrain/README.md#custom-lane) | A grid of ground heights |

## Quick Start

Follow the [Linux installation guide](install/README.md) to clone the project,
create the Conda environment and build the native controllers. From the
repository root, check that Digit starts walking.

```bash
conda activate digit_locomotion
python -m src run --seconds 6
```

ALIP-FB starts at 1 m/s. The six seconds cover startup. Look for `time_limit`
in the terminal and the report under `outputs/`. Add `--view` to follow
Digit in MuJoCo or [record a video](#render-a-video).

Compare three methods at 2 m/s with the same start seed. This example
includes six more seconds at the requested speed.

```bash
python -m src run --method alip-mpc --compare ppo td3 --speed 2 --seconds 12
```

For a full 60-second hold, use the [duration for your speed](docs/flat-ground.md#single-episode).
To compare a new method with a baseline on uneven ground, [score a crossing](#score-a-crossing).

### Choose a Controller

| `--method` | How it controls Digit |
| --- | --- |
| `alip-fb` | Plans steps with an angular momentum linear inverted pendulum (ALIP) model and steers using foot loads. |
| `fourier-lip` | Combines periodic Fourier trajectories with inverted-pendulum foot placement. |
| `alip-pdpi` | Adds proportional–derivative heading and proportional–integral speed feedback to the ALIP gait. |
| `alip-mpc` | Uses model predictive control to plan foot placement. |
| `ppo` | Adjusts hip yaw and the forward command on top of the ALIP gait. |
| `ddpg`, `td3`, `sac` | Also adjust the hip pitch and knee targets of both legs. |

`run` uses the published flat, push and terrain controllers. Choose
`--preset optimized` for the gaits tuned on uneven ground. Add `--rl-off`
to disable the primary policy while keeping its underlying gait.

[Speed commands](docs/flat-ground.md#single-episode) · [Custom terrain](configs/terrain/README.md#custom-lane) · [Push example](scripts/README.md#run-the-locked-td3-controller)

## Simulation Results

### Walking at Different Speeds

Digit completed all **432 constant-speed walks** and **48 speed sweeps** from
1 to 3 m/s and back. The largest mean errors occurred below 2 m/s.

![Signed mean speed error by command and the range of individual errors for each controller](docs/media/speed.png)

Each cell averages six starts at one speed. Positive values mean Digit walked
faster than commanded. Each dot shows one walk’s mean error over the 60-second
hold. The dashed lines mark the [±5 cm/s limit](docs/flat-ground.md#core-acceptance).
DDPG ran **4.7 cm/s fast at 1 m/s**. ALIP-PDPI stayed within **0.4 cm/s**
across all 54 holds.

### Push Recovery

Digit walks at 2 m/s and receives a **100 N sideways push** during left
support. The gray band marks the 0.10 s push. Each curve shows sideways
displacement relative to the start of the clip.

![Lateral displacement for eight controllers aligned at the start of the push](docs/media/push.png)

Digit can regain its speed and still be a few centimetres off course.
Across all 384 pushes, the slowest [velocity recovery](src/commands/README.md#push-recovery)
took **0.66 s** after release.

### Terrain Traversal

Heading error measures how far Digit turns away from the intended direction.
We set a limit of **0.20 rad (11.5°)** to score straight walking. Each pair of
dots shows the peak error from two starts on the intermediate courses
(profile B, 96 trials). The mixed course links uneven
ground, a 5° ramp and a flight of stairs.

![Peak heading error for eight controllers on six terrain types](docs/media/terrain.png)

On the courses shown, peak heading error stayed below 0.067 rad on the
5° ramp and reached 0.176 rad on uneven ground.

Digit passed **432/432 standard trials** (240 basic and 192 intermediate).
The [traversal criteria](data/README.md#traversal-criteria) allow
[contact between the feet](data/README.md#foot-contact).

### Gait Tuning and RL on Uneven Ground

We tested the same controllers at 1 m/s on **six additional random surfaces**.
Each patch measured 4 m × 2 m with up to 6 cm of relief.
Two starts per patch gave 12 trials per controller.

We changed the step width for all eight controllers and kept the policy weights
fixed. PPO and SAC also use a different step period and speed feedforward.
Fourier-LIP has [additional changes to steering and foot placement](data/README.md#gait-changes).

Each entry counts passes out of 12. The last row disables learned corrections
on the optimized gait. A dash means the controller has no learned component.

| Gait | ALIP-FB | Fourier-LIP | ALIP-PDPI | ALIP-MPC | PPO | DDPG | TD3 | SAC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original | 10 | 7 | 10 | 8 | 7 | 8 | 8 | 9 |
| Optimized | **11** | **9** | **11** | **12** | **11** | **12** | **11** | **12** |
| Optimized, RL off | — | — | — | — | 11 | 11 | 9 | 12 |

**Gait tuning raised the score from 67/96 to 89/96** on the same six surfaces.
Performance on new surfaces remains untested for these gaits.

How much did the learned corrections contribute? We tested each hybrid
controller twice on the same starts, with its policy disabled and enabled.

| Gait | RL off | RL on | Additional passes with RL |
| :--- | :---: | :---: | :---: |
| Original | 14/48 | 32/48 | +18 |
| Optimized | 43/48 | 46/48 | +3 |

Most of the improvement came from gait tuning. On the optimized gait,
TD3 passed two more trials and DDPG one more. PPO and SAC had the same
pass counts with RL on and off.

### Heading Errors on Uneven Ground

The [final scene](docs/media/README.md#watch-the-comparison) **(53–61 s in the full MP4)** shows the first start on one tuning surface.
ALIP-FB, PPO and TD3 exceed the 0.20 rad heading limit. Fourier-LIP stops
at a toe motor speed limit. All eight pass on the second start.

![Heading during the last scene, with the first limit violation marked by a cross](docs/media/heading.png)

Crosses mark the first violations. The 2 kHz simulation caught PPO’s brief
peak of 0.2009 rad between two samples on the 50 Hz plot.

[Results and settings](data/README.md) · [Gait parameters](data/README.md#gait-changes) · [Seven failed trials](data/README.md#seven-misses)

## Development

### Implement a Controller

Start with [feedback.py](scripts/examples/feedback.py). This function runs
every 20 ms. It asks for more forward speed when Digit falls behind and
uses heading and yaw rate to steer back on course.

```python
from src.control import Correction


def controller(state, command):
    return Correction(
        forward=0.3 * (command.vx - state.vx),
        yaw=0.3 * (state.yaw - command.yaw) + 0.08 * state.yaw_rate,
    )
```

Compare the example with the built-in ALIP-FB feedback. Both use the same
gait. To change the gait under your controller, set `--method` to any of the
four model-based methods.

```bash
python -m src run --controller scripts/examples/feedback.py --compare alip-fb --seconds 6
```

For a feedback law with memory, define a callable `Controller` class with
`reset(state)`. The [interface guide](docs/interfaces.md#python-controllers)
describes the inputs, units and limits.

### Write a Gait Planner

Start with [gait.py](scripts/examples/gait.py). It uses the same foot placement
as the built-in ALIP-MPC controller. Compare the two on the default 66-second walk.

```bash
python -m src run --method alip-mpc --planner scripts/examples/gait.py --compare alip-mpc
```

The example returns `step.mpc()`. To see where a new rule fits, this
illustrative edit requests a 2% wider step. The published results use the
original solver.

```python
def plan(step):
    forward, left = step.mpc()
    return forward, 1.02 * left
```

You can also compute both coordinates directly from the
[predicted landing state](docs/interfaces.md#foot-placement). Use metres
relative to the stance foot. The gait puts the foot on the swing side and
limits the width to 0.10–0.60 m.
ALIP-MPC keeps its speed and heading feedback, swing trajectory, inverse
kinematics and joint control. For full control of all twelve leg targets,
the [standalone Gait interface](docs/interfaces.md#gait-class) requires
your own trajectory generator, startup sequence and balance feedback.

### Score a Crossing

Compare your planner with its parent on a [published surface](data/README.md#phase-4--uneven-ground-at-1-ms).
The unmodified example and ALIP-MPC should agree.

```bash
python -m src benchmark --surface rough-a --preset optimized \
    --planner scripts/examples/gait.py --compare alip-mpc
```

Choose `rough-a` through `rough-f`. Each method gets the same start, a
1 m/s command and up to 35 seconds to cross. The first recorded start is
the default. The [case table](data/uneven-ground.json) lists both seeds.
In `report.json`, read each episode’s `course.traversal`, `course.failures`
and `course.contact_checked_pass`. The [traversal score](data/README.md#traversal-criteria) includes heading
and ground support. For unexpected contacts, `course.contact_audit.events`
lists the bodies involved, the physics tick and the normal force.
`course.contact_audit.terminal` covers the final pose.

### Configure a Trial

| Question | Command |
| --- | --- |
| Can Digit follow a changing command? | `python -m src run --method alip-pdpi --command-plan 6:3 36:1` |
| How does it recover from a lateral push? | `python -m src push --method td3 --speed 2 --forces 0 100` |
| What changes when TD3 is disabled? | `python -m src run --method td3 --rl-off --compare td3 --preset optimized` |
| How does my planner handle uneven ground? | Add `--terrain-config outputs/demo-input/lane.json` after [creating a lane](configs/terrain/README.md#custom-lane). |

Both Python extensions work with `run`, `push` and `replay`.
Combine `--planner` and `--controller` on `alip-mpc` to change both foot placement
and feedback. The same `--preset` applies to all named methods.
A standalone `Gait` supplies its own settings.
A [control file](configs/README.md) replaces the primary method’s entire
control configuration. Use `--compare` with the same method to keep a
baseline alongside the edited settings.
For a learned policy, start with the [training guide](docs/training.md) or
the [Gymnasium adapter](docs/interfaces.md#python-evaluation).

### Inspect the Output

`run` prints its output directory. To name it yourself, pass `--output outputs/my-walk`.
For walks without video, `report.json` lists `methods` and `episodes` in the same order. Check
`termination_reason` and `duration_seconds` first. A walk that reached the
time limit can still miss a [scoring criterion](docs/flat-ground.md#core-acceptance).

| Measurement | Episode field |
| --- | --- |
| Mean speed including startup (m/s) | `mean_forward_speed` |
| Time and mean speed at the requested command | `full_command_seconds`, `full_command_mean_forward_speed` for scheduled gaits |
| Peak absolute heading error at 2 kHz (rad) | `max_physics_heading_rad` |
| Largest custom feedback requests (m/s, rad) | `peak_abs_requested_forward_m_s`, `peak_abs_requested_yaw_rad` |

`config.json` records the task, `effective_config.json` the applied settings
and `provenance.json` the input files. With `--compare`, look up each
method by its label in `effective_config.json`. A single walk stores the
settings directly.

### Render a Video

Install [FFmpeg and a rendering backend](install/README.md#rendering-and-recording).
On a headless Linux machine with EGL, set `MUJOCO_GL=egl`.

```bash
python -m src run --method alip-mpc --compare td3 --seconds 6 --video --output outputs/movie
```

Open `outputs/movie/comparison.mp4` for synchronized playback at normal speed.
For video, `report.json` stores each panel's episode in `policies[i].episode`
and its settings in `policies[i].effective_configuration`. The motion samples
are in `traces.json`. To inspect a published terrain case, see [case replay](scripts/README.md#replay-one-case).

### Project Structure

| Path | Contents |
| --- | --- |
| [install/](install/README.md) | Conda environment and CMake build |
| [models/](models/README.md) | Digit geometry, dynamics and [policy checkpoints](models/checkpoints/README.md) |
| [configs/](configs/README.md) | [Controller presets](configs/controllers), gains, gait parameters and courses |
| [data/](data/README.md) | Initial states and recorded results |
| [src/walking.py](src/walking.py) | Built-in methods and Python extensions |
| [src/commands/](src/commands/README.md) | Command-line entry points and report writers |
| [src/simulation/](src/simulation/README.md) | MuJoCo physics, terrain and contact measurements |
| [src/reference/](src/reference/README.md) | Step timing, foot placement and gait trajectories |
| [src/control/](src/control/README.md) | Tracking, balance feedback and actuator limits |
| [src/native/](src/native/README.md) | C++ ALIP, MPC and closed-chain kinematics |
| [src/learning/](src/learning/README.md) | Policy environments, observations, rewards and learning algorithms |
| [scripts/](scripts/README.md) | Example controllers, replay, result checks and plotting |
| [docs/](docs/architecture.md) | Control architecture, [interfaces](docs/interfaces.md), [plots and videos](docs/media/README.md) |
| [tests/](tests/README.md) | Python and native tests |
| `build/`, `runs/`, `outputs/` | Local build products, training runs and evaluation reports |

### Test a Change

Check the controller and planner interfaces after an edit.

```bash
python -m pytest tests/commands/test_evaluation.py -q -k "walker or planner or walking_extensions or stateful_controller or surface_benchmark"
```

The [full check](tests/README.md#choose-a-check) also runs native tests,
simulations, short training runs and policy evaluation.

```bash
python -m src check --output outputs/check
```

[Train a policy](docs/training.md) · [Add a course](configs/terrain/README.md#custom-lane) · [Scoring criteria](data/README.md#traversal-criteria)
