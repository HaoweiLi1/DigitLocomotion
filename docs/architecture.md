# 🏗️ Architecture

[← Project](../README.md) · [Interfaces](interfaces.md) · [Run](flat-ground.md) · [Source map](../src/README.md)

DigitLocomotion composes eight methods from a shared robot model, reference generators,
feedback controllers and episode loop. The CLI chooses and configures those components.

## Control loop

```mermaid
flowchart LR
    C[Velocity command] --> R[ALIP / Fourier reference]
    S[State and contacts] --> R
    S --> F[Speed and heading feedback]
    S --> P[RL residual policy]
    R --> T[Motor targets and effort]
    F --> T
    P -->|Forward correction| R
    P -->|Yaw and leg corrections| T
    T --> M[MuJoCo integration]
    M --> S
    S --> E[Episode metrics and reports]
```

The non-RL methods use configured feedback with ALIP or Fourier targets. The four RL methods
add a saved residual policy to the ALIP pipeline. The [controller files](../configs/controllers)
select the gait settings, feedback and frozen policy for each method.
The deployed yaw scale reaches zero at 3.0 m/s.
Non-RL methods and zero residual provide controls for measuring the learned contribution.

The optional four-action task uses the same scheduled ALIP reference and
feedback. Its actor offsets left and right hip-pitch and knee position targets before
PD tracking. Zeroing those four inputs runs the common controller on the identical
start and command. [Joint action contract](interfaces.md#independent-hip-and-knee-residual-task)

The [six-action task](interfaces.md#combined-residual-task) adds a forward
command correction and a paired hip-yaw correction to the four leg corrections.
Frozen evaluation loads the actor and its saved task. The current
terrain and disturbance runners also apply the deployed policy schedule. Replay
strata, the frozen parent and measured terrain contacts used for training
remain outside the policy input.

## Component ownership

| Layer | Owns | Main files |
| :--- | :--- | :--- |
| Robot/resources | Coordinate order, declared limits and resource roots | [robot.py](../src/robot.py), [paths.py](../src/paths.py) |
| Simulation | Model loading, reset, state conversion and integration | [simulation/](../src/simulation/README.md) |
| Reference | Gait phase, landing targets, IK and preparation | [reference/](../src/reference/README.md) |
| Control | Target tracking, speed and heading feedback | [control/](../src/control/README.md) |
| Learning | Task, residual actions, algorithms and episode metrics | [learning/](../src/learning/README.md) |
| Commands | Options, composition, experiment execution and reports | [commands/](../src/commands/README.md) |
| Native | ALIP/MPC, model equations and closed-chain solving | [native/](../src/native/README.md) |

## One control decision

1. Read the task observation and obtain a residual or hand-designed feedback action.
2. Hold the policy action for 40 physics steps while updating references and feedback each step.
3. Resolve motor targets, apply PD/feedforward effort and integrate the loaded MuJoCo model.
4. Accumulate displacement, velocity, posture, contact and effort measurements.
5. Return the next observation, reward and episode outcome.

The default physics interval is **0.5 ms**; a policy decision spans **20 ms**. Contact-aware
heading feedback uses normal loads from the left and right feet. The ALIP stance clock is time-based.
The native bridge contains 20 motor and 10 passive coordinates, with explicit mappings to the
arm-fixed MuJoCo model.

## Extension points

**Feedback.** Start with [feedback.py](../scripts/examples/feedback.py). The
[walker loader](../src/walking.py) loads the function and
[`baseline_policy`](../src/learning/baselines.py) calls it once per decision.
ALIP-FB and Fourier-LIP keep their lateral control and scheduled feedforward.
ALIP-PDPI and ALIP-MPC convert corrections to stance-dependent actions.

**Gait.** [gait.py](../scripts/examples/gait.py) selects the next
[foot placement](interfaces.md#foot-placement) inside ALIP-MPC. The native
controller predicts the landing state, calls `plan(step)` and uses its
result to generate the swing trajectory and solve inverse kinematics.
A [standalone Gait](interfaces.md#gait-class) can instead provide all
twelve joint targets for [PD tracking](../src/control/pd.py).

**Presets.** [walking.py](../src/walking.py) reads one [method file](../configs/README.md)
and builds an environment and policy. The same pair drives a walk, a push test
or a video. Pass a Python file directly for new feedback or joint trajectories.

**RL algorithm.** Follow [PPO](../src/learning/ppo.py) from `choose_action` and `learn`
through [training](../src/commands/train.py) and [frozen loading](../src/learning/policies.py).
Keep the optimizer independent of MuJoCo. Declare the checkpoint format and reuse
`policy_env` for scheduled tasks. Verify a numerical update, resume training from a snapshot,
then reload the frozen actor and compare its actions on identical inputs. The
[Gymnasium adapter](../src/learning/gymnasium_env.py) uses the same factory for scheduled
and unscheduled tasks.

For a comparison, run a paired scenario with unchanged model, command and reset seed.
Check the applied action, termination reason and trajectory against the saved report.
Use the [test map](../tests/README.md) for component and end-to-end coverage.

## Dependencies and state

Commands import library components; the numerical RL algorithms consume arrays. The environment
composes simulation, reference and control and owns episode state. Each reset initializes gait,
feedback and task state. Controllers use the actuator bounds declared in `robot.py` together with
the loaded model's effective limits.

Configurations live in [configs/](../configs/README.md). The `evaluate` command reads the saved policy task.
Named walks, pushes and case replays use the [method settings](../configs/controllers)
for the controller. Runtime reports live in `runs/` or `outputs/`; selected weights are in
[models/checkpoints/](../models/checkpoints/README.md) and recorded results in [data/](../data/README.md).
