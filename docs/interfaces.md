# State, Action & Report Interfaces

[← Project](../README.md) · [Architecture](architecture.md) · [Run](flat-ground.md) · [Training](training.md)

The flat-ground pipelines use metres, seconds, radians and newton-metres. World axes describe
planar displacement and velocity; motor angles follow the ordering in
[robot.py](../src/robot.py).

## Timing and state

| Quantity | Default | Owner |
| :--- | ---: | :--- |
| Physics interval | 0.0005 s | MuJoCo model / simulation |
| Physics steps per policy decision | 40 | Saved task `action_repeat` |
| Policy interval | 0.02 s | Environment |
| Default walk | 3,300 decisions / 66 s | `run --seconds` includes startup |
| Reset velocity noise | 0.02 m/s | Saved task |

MuJoCo quaternions use `w, x, y, z`; PyBullet uses `x, y, z, w`. The simulation layer owns
conversion and joint mapping. The native ALIP bridge uses 20 motor and 10 passive coordinates.

## Model variation

The optional task key `model_variation` changes the simulated robot and ground. Controller
settings, gait references and observation layouts stay as saved.

| Field | Default | Range | Effect |
| :--- | ---: | :--- | :--- |
| `mass_scale` | 1.0 | 0.5 to 2.0 | Multiplies the mass and inertia of every robot body |
| `payload_kg` | 0.0 | 0 to 30 kg | Mass added at the centre of mass of `base`, after `mass_scale` |
| `friction` | model value, 0.7 | above 0, up to 2.0 | Sliding coefficient of the ground plane and terrain boxes |

The ground has contact priority, so its coefficient governs foot contacts. `baseline` and
`evaluate` take `--model-variation KEY=VALUE [KEY=VALUE ...]`; validation, curriculum and
benchmark scenarios take a `model_variation` object. `effective_config.json` records the
variation with its defaults (`null` without the key) and `total_mass_kg`, 47.93 kg for the
model file; `mechanical_cost_of_transport` uses that mass.
[mujoco.py](../src/simulation/mujoco.py) owns the model edit.

## Reach saturation

The optional control-configuration key `reach_saturation` accepts `"support-height-v1"`; any
other value is rejected. Without the key a walking IK that stops on a joint bound ends the
episode with `control_infeasible`. With it, the uncoordinated ALIP solve and the coordinated
Fourier-LIP solve issue the nearest checked pose: a support knee on its bound is held and the
COM-height row is dropped, and a swing knee on its bound moves the swing-foot xy target back
toward the measured foot position. `effective_config.json` records the key, and episode reports
add `reach_saturation_steps`, the physics steps of the episode issued from a saturated solve.
Runs without the key keep their trajectories and report fields.
[Reference layer](../src/reference/README.md#reach-saturation)

## Selected RL actions

The PPO preset uses two normalized actions, `[yaw, forward]`, in `[-1, 1]`.
DDPG, TD3 and SAC use the [combined residual task](#combined-residual-task).
All four share the following first two outputs.

| Action | Physical correction |
| :--- | :--- |
| `yaw` | Left/right hip yaw: `+0.04 × yaw`, `−0.04 × yaw` rad |
| `forward` | ALIP forward command: `0.8 × forward` m/s |

On the policy speed schedule the swing-side yaw correction carries the scheduled
`swing_yaw_scale`, both sides carry `yaw_action_scale`, and the schedule's forward feedforward
adds to the forward correction within the same ±0.8 m/s range. Motor targets and efforts use
the existing joint, velocity and torque limits. A two-second startup ramp is part of the speed
task, and observation 54 carries the applied command.

### Optional push response

Omit `push_response` for the default behavior. Three optional scheduled-policy modes
share the existing observations, actions, torque limits and causal disturbance estimator.
`capture` reduces the COM target by up to 5 mm and relieves the forward command by
up to 0.40 m/s during a backward impulse. `capture-yaw` adds recovery damping when
backward relief overlaps lateral recovery. `capture-landing` also handles aligned repeats.
Unknown modes raise an error.

Native read-only `raw_width_m` and `planned_width_m` give
the last requested and bounded step widths in metres, positive toward the
swing side in the stance heading frame.
In `capture-landing`, on detection of a separated aligned lateral impulse,
enable the existing load-limited toe roll and recovery yaw gains if toe
roll is not already active. Preserve swing limits, path feedback and
backward-overlap damping. Native read-only `swing_target_m` and
`swing_measured_m` use the same axis as step width. They give the
instantaneous pre-IK target and measured toe-pitch spacing.
The native ALIP property `height_rate_m_s` supplies the finite vertical COM target velocity
relative to the stance toe, positive upward. It defaults to zero and resets at initialization.

### Independent hip and knee residual task

`--action-layout hip-knee-v1` on the scheduled `speed-yaw-v1` task gives the actor four
normalized actions. In order these add up to ±0.04 rad to the left hip pitch, left knee,
right hip pitch and right knee reference positions before target limiting and PD.
The nominal reference velocities and scheduled forward feedforward are retained. The policy
has no yaw or velocity-command action. The 65 observations keep indices 0–55 below,
store the four previous normalized joint actions in 56–59, filtered velocity in 60–61,
stance-signed heading and yaw rate in 62–63, and startup fraction in 64. Checkpoints
save the action layout.

### Combined residual task

On scheduled ALIP, `--action-layout combined-v1` combines the two normalized speed
outputs with the four hip and knee outputs above in that order. Apply the yaw scales
and forward feedforward bound exactly as for the two-action actor. The four position
corrections leave reference velocities unchanged. Action cost and history use the six
original normalized requests. The issued yaw and forward fields report actual offsets.

The 67 inputs preserve indices 0–55 below. Indices 56–61 are the six previous requests
(zero at reset), 62–63 are filtered planar velocity, 64–65 are stance-signed heading
and yaw rate with the speed scales, and 66 is startup fraction. The direct yaw feature
connection maps 64–65 to output 0. The layout stays fixed on physical courses without
a height scan. Only a compatible six-action scheduled actor can initialize these means.

## Speed observation layout

The two-action PPO preset uses 64 observations. DDPG, TD3 and SAC use
the [67-input layout](#combined-residual-task). Slices below use Python half-open indexing.

| Slice | Value | Units / frame |
| :--- | :--- | :--- |
| `0:12` | Leg motor positions | rad |
| `12:24` | Motor velocities / declared limits | dimensionless |
| `24:36` | Reference position minus measured position | rad |
| `36:40` | Base quaternion | MuJoCo `wxyz` |
| `40:43` | Base linear velocity | m/s, base |
| `43:46` | Base angular velocity | rad/s, base |
| `46` | Height change from reset | m, world vertical |
| `47` | Filtered forward-speed error / 0.5 | world-X |
| `48` | Lateral displacement / 0.3 | world-Y |
| `49:52` | Phase sine, cosine and stance sign | dimensionless |
| `52:54` | Left/right contact indicators | binary |
| `54:56` | Commanded planar velocity (applied forward command on the schedule) | m/s, world-XY |
| `56:59` | Previous applied `[yaw, −yaw, forward]` corrections | normalized |
| `59:61` | Filtered planar velocity | m/s, world-XY |
| `61:63` | Stance-signed heading / 0.1 and yaw rate / 0.5 | normalized |
| `63` | Startup ramp fraction | dimensionless |

## Episode reports

The generic episode report samples lateral displacement and tilt at decision
boundaries. The field comparison
records the peaks within each decision at the physics rate. Use its case
table for traversal claims.

`baseline` and `evaluate` save episode records in `report.json` and effective task settings in
`effective_config.json`. The report includes:

| Field | Meaning | Unit / sampling |
| :--- | :--- | :--- |
| `duration_seconds` | Scored simulation duration | s |
| `mean_forward_speed` | Forward displacement / scored duration | m/s |
| `second_half_mean_forward_speed` | Mean speed over the latter half | m/s |
| `max_physics_heading_rad` | Largest absolute heading error | rad, each physics step |
| `max_lateral_offset` | Largest absolute world-Y displacement | m, each control decision |
| `max_tilt` | Largest base tilt | rad, each control decision |
| `velocity_rmse` | Time-weighted instantaneous velocity error | m/s, `[x, y]` |
| `filtered_velocity_rmse` | Time-weighted filtered-velocity error | m/s, `[x, y]` |
| `cycle_velocity_rmse` | Complete-cycle velocity error | m/s, `[x, y]` |
| `torque_saturation_fraction` | Historical tracking-stage clip events / (12 × physics steps) | dimensionless |
| `stance_yaw_clip_events` | Additional clipping decisions in the stance yaw controller | count |
| `applied_torque_limit_fraction` | Fraction of accepted drive samples at the effort bound after speed braking | dimensionless |
| `peak_motor_speed_rad_s` | Largest accepted joint-output speed by drive | rad/s, each physics step |
| `speed_braking_steps` | Physics steps in which the speed envelope changed a torque command | count |
| `termination_reason` | Episode outcome | string |

Scheduled runs, non-RL and RL, add the command and hold fields:

| Field | Meaning | Unit / sampling |
| :--- | :--- | :--- |
| `applied_command_m_s`, `command_target_m_s` | Slewed forward command and its target at the last decision | m/s |
| `full_command_seconds` | Time since the applied command reached its target after the settle time | s |
| `full_command_positive_work_j` | Positive joint work over exactly the same hold interval | J |
| `full_command_mean_forward_speed` | Forward displacement / `full_command_seconds` | m/s |
| `full_command_after_30s_mean_forward_speed` | Mean speed after the first 30 s of that interval | m/s |

The speed task keeps `joint_residual_radians` and `forward_command_correction_m_s` as requests.
`issued_hip_yaw_offset_rad` includes stance and speed scaling. `combined_forward_offset_m_s`
includes gait feedforward and clipping. Subtracting feedforward gives `issued_forward_residual_m_s`.
These are the last accepted reference offsets in the decision, before the startup ramp.
They are null if the decision committed no physics step. Tracker and yaw clipping can affect
the same drive on the same tick. Use the applied fraction for final saturation.

The PDPI and MPC feedback option `antiwindup` defaults to `legacy-v1` for archived gains.
`combined-v2` checks both the normalized PI action range and the remaining range after gait
feedforward. The reference adds feedforward once. Both limits are ±0.8 m/s.

For these runs each complete gait cycle in `cycle_velocity_rmse` is scored against the command
applied at that cycle.

`time_limit` is a truncation. Physical task boundaries and classified control failures terminate
the episode. [rollout.py](../src/learning/rollout.py) owns metric aggregation;
[env.py](../src/learning/env.py) owns the task and physics-step heading accumulator.

## Python controllers

[Run the examples](../README.md#implement-a-controller) from the repository root.
Both flags execute a local Python file. Use code you trust.
Feedback functions and standalone gaits receive the following inputs.
Foot placement uses a separate [landing prediction](#foot-placement).

| Input | Meaning |
| --- | --- |
| `command.vx`, `command.vy`, `command.yaw` | Applied velocity (m/s) and heading (rad). Scheduled walks follow world +X with `vy = 0` and `yaw = 0`. |
| `state.time` | Simulation time in seconds |
| `state.vx`, `state.vy` | Filtered world velocity in m/s, updated at the decision rate |
| `state.yaw`, `state.yaw_rate` | Heading error relative to the commanded direction and world yaw rate (rad, rad/s) |
| `state.stance`, `state.phase` | Left −1, double 0 or right +1 support and step fraction from 0 to 1 |
| `state.position`, `state.velocity` | Copies of the twelve leg motor angles and rates in rad and rad/s |
| `state.base_position`, `state.roll_pitch` | World pelvis position (m), roll and pitch (rad) |
| `state.foot_position("left")`, `state.foot_position("right")` | World sole positions (m) |
| `state.physics` | Live simulation for reading additional sensors and calling existing reference generators. Leave model and state unchanged. |

### Feedback function

Pass a file defining `controller(state, command)` to `--controller`.
For a controller with memory, define a no-argument `Controller` class.
Its optional `reset(state)` runs before the first `__call__(state, command)`
of each walk.
Return a [Correction](../src/control/__init__.py) every 20 ms. A positive
`forward` adds speed in m/s. A positive `yaw` applies a corrective hip
rotation for positive heading error. The selected gait supplies the
stance signs, command ramp and limits. The function replaces the outer
speed and heading feedback. The gait still handles stance and foot contact
when distributing the correction to the joints.

- ALIP-FB and Fourier-LIP keep lateral feedback. The forward correction
  plus feedforward is bounded by `speed_correction_limit`. The gait
  applies `yaw_limit_rad` and any scheduled soft clipping to yaw.
- ALIP-PDPI and ALIP-MPC normalize the requests by 0.8 m/s and 0.04 rad,
  clip each to [−1, 1], then apply the gait's stance and yaw scaling.

### Foot placement

Pass a file defining `plan(step)` to `--planner`. This selects `alip-mpc` by
default. The controller calls the function at each stance change and every
20 ms during the step. [The example](../scripts/examples/gait.py) calls
`step.mpc()` to get the next landing from the built-in three-step solver.
Returning your own pair directly skips that solve. Use a stateless function
of the snapshot. The same function may serve multiple runs in a push test.

Use the stance foot as the origin, with forward and left axes aligned to
the heading at the start of the step. Return two finite coordinates in
metres. The controller limits forward placement to ±0.70 m and step width
to 0.10–0.60 m. It uses the magnitude of the lateral coordinate and places
the foot on the swing side.

| Field | Meaning |
| --- | --- |
| `step.stance`, `step.phase` | Support leg (−1 left, +1 right) and fraction of the step completed |
| `step.remaining_s`, `step.period_s` | Time to touchdown and nominal duration of the next step (s) |
| `step.height_m`, `step.width_m` | ALIP centre of mass height and nominal step width (m) |
| `step.command` | Internal velocity target after feedback and impact scaling (m/s) |
| `step.position` | Predicted centre of mass position at touchdown (m) |
| `step.velocity` | Predicted ALIP momentum (Ly, −Lx) divided by mass times height (m/s) |

### Gait class

Use `python -m src run --planner my_gait.py` without `--method` or `--controller`
to generate all joint targets and handle startup and feedback yourself.
Export a class named `Gait` with a no-argument constructor. The simulator
calls `reset(state)` at the start of each episode and `update(state, command)`
to initialize the targets and before each 0.5 ms physics step. Use
`state.time` for trajectory timing. The first two calls can share time zero.

This template assumes you already have a trajectory generator called
`targets`. For a runnable example that keeps the existing balance controller,
start with [foot placement](#foot-placement).

```python
from src.reference.planner import GaitTarget


class Gait:
    def reset(self, state):
        self.initial_pose = state.position.copy()

    def update(self, state, command):
        q, dq, stance, period_s = targets(self.initial_pose, state, command)
        return GaitTarget(q, dq, stance, period_s)
```

Return [GaitTarget](../src/reference/planner.py) with two finite arrays of
shape `(12,)`, a support leg and a positive step period in seconds.
Use left leg then right leg, each in hip roll, hip yaw, hip pitch, knee,
toe A, toe B order. The joint order is defined in [robot.py](../src/robot.py).
Standalone gaits use [PD tracking](../src/control/pd.py) on flat ground or
a [course](../configs/terrain/README.md#custom-lane). In single support,
standalone gaits apply zero PD torque to the stance toes.
The support knee and hip roll receive feedforward compensation. Configure
these gains with a copy of [walking_pd.json](../configs/walking_pd.json)
passed to `--control-config`. The velocity
filter uses twice the current step period. The simulation stops at 0.5 rad
of heading error. The [traversal score](../data/README.md#traversal-criteria)
uses a stricter limit of 0.20 rad.

## Python evaluation

Use the same walker as the CLI for your own analysis.

```python
from src.learning.rollout import run_episode
from src.walking import make_walker, method_config

task = dict(desired_velocity=[1., 0.], seed=42, action_repeat=40,
            initial_velocity_noise=.02, max_steps=300)
env, policy = make_walker(method_config("alip-mpc"), task)
record = run_episode(env, policy)
print(record["duration_seconds"], record["mean_forward_speed"])
```

Each `run_episode` resets the environment and the built-in speed integrator.
Both extension arguments accept a Python file path or a callable. Pass one
to keep the other part of the built-in controller.

```python
from scripts.examples.feedback import controller
from scripts.examples.gait import plan

env, policy = make_walker(method_config("alip-mpc"), task,
                          controller=controller, planner=plan)
```

Use `controller` with any model-based method and `plan` with ALIP-MPC.
For a full gait, pass the class as `make_walker({}, task, planner=Gait)`.
For a frozen policy, `rl_off=True` sets its residuals to zero.

The [Gymnasium adapter](../src/learning/gymnasium_env.py) provides `reset` and `step`
for external RL libraries.
