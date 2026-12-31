# Training and checkpoints

[← Project](../README.md) · [Run selected policies](flat-ground.md) · [Interfaces](interfaces.md) · [Results](../data/README.md)

PPO, DDPG, TD3 and SAC share the same simulation task, episode metrics and checkpoint utilities.

The training report records whether gradients ran and whether actor parameters changed.
`policy_quality: "not_evaluated"` leaves performance assessment to a separate evaluation.

[train.py](../src/commands/train.py) resolves the CLI options, training inputs and
agent configuration. [Trainer](../src/learning/trainer.py) runs the episodes,
validates policies and writes checkpoints. [curriculum.py](../src/learning/curriculum.py)
selects the task for each episode.

## Algorithms

| Method | Implementation | Learning path |
| :--- | :--- | :--- |
| [PPO](https://arxiv.org/abs/1707.06347) | [ppo.py](../src/learning/ppo.py) | Rollouts, GAE and clipped policy/value updates |
| [DDPG](https://arxiv.org/abs/1509.02971) | [ddpg.py](../src/learning/ddpg.py) | Replay, deterministic actor and target networks |
| [TD3](https://arxiv.org/abs/1802.09477) | [td3.py](../src/learning/td3.py) | Twin critics, delayed actor updates and target smoothing |
| [SAC](https://arxiv.org/abs/1801.01290) | [sac.py](../src/learning/sac.py) | Stochastic actor, twin critics and entropy optimization |

Start fresh for each algorithm. `--initialize-from` accepts compatible actors of
the **same algorithm** only.

### Independent hip and knee residual training

On the scheduled flat-ground task, `--action-layout hip-knee-v1` selects the four
hip-pitch and knee position residuals. Set `--reward-version speed-yaw-v1`,
`--pd-config configs/training/policy-schedule.json` and `--action-limit 1`.
Choose a forward command within the schedule’s 1–3 m/s range, for example
`--desired-velocity 2 0`. Start each run with fresh actor, critic and optimizer state.

## Start a training run

Run from the project Conda environment. This example creates a 12,000-decision PPO run using
the `filtered-v2` task and evaluates it every 6,000 decisions:

```bash
python -m src train --algorithm ppo --reward-version filtered-v2 \
  --ppo-update-version ppo-robust-v2 --seed 7 --total-steps 12000 \
  --validation-every 6000 --validation-seeds 101 103 --save-every 1 \
  --output runs/ppo-example-01
```

Use `train --help` for task versions, curriculum, algorithm parameters and initialization.
[configs/training/](../configs/training/README.md) contains the scheduled speed curriculum;
[configs/terrain/](../configs/terrain/README.md) contains the terrain-v4 curriculum and courses.

## Scheduled speed task

A controller file with a `speed_schedule` selects the scheduled ALIP gait for the policy task.
The selected baseline actor supplies the two normalized `[yaw, forward]` corrections on top of the schedule's
gait, landing offsets and forward feedforward. The applied command starts at the
standing-start limit and slews to the requested speed, and observation 54 carries the
applied command. The selected PPO trained with full learned yaw authority at all nine
commands. Its checkpoint contains the original controller settings. To use those settings
for a new training run, extract them to a temporary file:

```bash
training_control=$(mktemp)
python - "$training_control" <<'PYTHON'
import json
import sys
from pathlib import Path

from src.learning.policies import load_frozen_policy

policy = load_frozen_policy(Path("models/checkpoints/ppo.pt"))
Path(sys.argv[1]).write_text(json.dumps(policy.task["control_config"]))
PYTHON
python -m src train --algorithm ppo --reward-version speed-yaw-v1 \
  --pd-config "$training_control" --action-limit 1 \
  --desired-velocity 2.0 0 --max-steps 1500 --seed 9601 --total-steps 300000 \
  --training-schedule configs/training/curriculum-schedule.json \
  --ppo-update-version ppo-robust-v2 --ppo-action-transform bounded-mean-v1 \
  --initial-action-std 0.4 0.03 --alpha 0.0003 --beta 0.0003 --gamma 0.99 \
  --batch-size 256 --rollout-steps 3072 --epochs 5 --gae-lambda 0.95 \
  --parallel-envs 12 --validation-every 50000 \
  --validation-seeds 9101 9103 --validation-max-steps 1250 \
  --validation-scenarios configs/training/validation-schedule.json --save-every 40 \
  --output runs/ppo-schedule-01
```

`--initial-action-std` gives one exploration standard deviation per action.
For flat-ground evaluation, pass `--policy-control-config configs/training/policy-schedule.json`.
This deployed schedule tapers the yaw residual above 2.5 m/s and closes it at 3.0 m/s.
`--desired-velocity V 0` sets the target and `--command-plan TIME:SPEED ...` retargets it
during the episode. [Frozen evaluation commands](flat-ground.md#commands)

## Parallel environments

`--parallel-envs N` steps N environment processes side by side for PPO training. Each
process owns one episode with its own seed, `seed + 1009 × episode`. A policy update uses
`--rollout-steps` decisions gathered across the environments; each environment's samples
form one segment that ends by value bootstrap. The workers share one compiled model, so each
adds about 10 MB of private memory. Curriculum weights count running episodes at
their planned length. Validation cases run on a second pool and return the same episode
records as serial validation. A parallel run has no `training_latest.pt`; `--resume`
continues serial runs.

## Validation, selection and continuation

The command evaluates frozen candidates on the configured validation seeds. The default
`completion-duration-v2` rule orders candidates by completion, duration for incomplete episodes,
cycle-speed tracking, lateral drift and action saturation. The selected actor is written to
`best.pt`. Final tests use a separate seed set, for example:

```bash
python -m src benchmark --checkpoint selected runs/ppo-example-01/best.pt \
  --seeds 211 223 --episodes 2 --output runs/ppo-example-test-01
```

<a id="benchmark-checks"></a>

`benchmark --checkpoint` pairs each actor with zero residual (`reference`) and stops before simulating if an
input overlaps a known training or validation case.

- **Evaluation seeds** must differ from the training and validation seeds saved in the given checkpoints.
- **Terrain** is rejected if it equals a training or validation course, or if a random section shares
  a layout seed with one, whatever its kind or height. An omitted seed is 0. Ramps, stairs and custom
  lanes have no layout seed, so only an identical configuration is caught. The check follows
  initialization sources.
- **Planned courses count as used.** Weights do not save where a block schedule stopped, so the check can
  reject a course the policy never met.
- **Missing initialization files** leave the terrain comparison unverified.
  The benchmark continues and lists the sources in `summary.md` and `summary.json`.
  Check `terrain_check.status` for `passed`, `incomplete` or `not_applicable` (flat).
  The top-level `status` describes job completion only.
- **`--baseline`** adds an original controller only on the default torque-limited speed task on flat
  ground. When the checkpoint uses a speed schedule, `pdpi` and `mpc` use their
  published gait and feedback settings with the same start, speed and duration.
  For courses see the [traversal gate](../data/README.md#traversal-criteria).

| File | Contents |
| :--- | :--- |
| `checkpoint.pt` | Latest saved policy and optimizer |
| `checkpoint_NNNN.pt` | Periodic policy snapshot |
| `best.pt` | Candidate selected by validation |
| `training_latest.pt` | Complete-episode continuation state |
| `validation.jsonl` | Validation events and episode measurements |
| `effective_config.json` | Resolved task, controller and algorithm settings |
| `provenance.json` | Input paths and file sizes |

## Training outcomes

Keep every learner in the comparison with its exposure and reason for stopping.
Use the selected checkpoint for `selected`. A `diagnostic` run finished without passing
selection, so report the protocol’s best or final candidate. For `stopped_at_flat_gate`
or `insufficient_exposure`, report only the checkpoint specified by the stopping rule,
if any. Leave `incomplete` runs unscored until missing evidence or defects are resolved.

## Continue or initialize

| Option | Restores | Use |
| :--- | :--- | :--- |
| `--resume` | Saved task, optimizer, replay/rollout, counters and random streams | Continue the planned CPU run from an episode boundary |
| `--finetune-from` | PPO actor, critic, optimizer moments and learned exploration | Start a new PPO stage with recorded overrides |
| `--initialize-from` | Compatible same-algorithm actor mean | Start a run with fresh critics, replay and optimizers |

For a run stopped before its planned budget:

```bash
python -m src train \
  --resume runs/ppo-stage1/training_latest.pt --output runs/ppo-stage2
```

`--stop-after-episodes` creates a deliberate episode-boundary stop while retaining the planned
budget. The [checkpoint implementation](../src/learning/checkpoint.py) owns restoration.
Time limits bootstrap value estimates; physical and classified control failures terminate them.
PPO advantage recursion stops at episode resets.

## Multi-scene schedules

Scheduled [combined-v1](interfaces.md#combined-residual-task) runs take their episode order from
`--training-schedule`. The [schedule fields](../configs/training/README.md#training-and-study-inputs) define
blocks, forces and courses. Failed episodes consume their slot, and only flat slots count towards
the command weights.

| Schedule | Used by | Initialization |
| :--- | :--- | :--- |
| [robustness.json](../configs/training/robustness.json) | PPO | Fresh PPO. |
| [independent.json](../configs/training/independent.json) | First independent runs | Fresh, zero deterministic mean |
| [adaptation.json](../configs/training/adaptation.json) | Three-stage runs | Fresh, with an action cost |
| [retention.json](../configs/training/retention.json) | Joint fine-tuning | Each learner's own parent actor, fresh critics and replay |

Use `--stop-after-episodes` to inspect exposure at a stage boundary before resuming. Episode rows
record the minimum heading margin (rad), slot outcomes, world impulses (N·s), first contacts above
1 N per foot and section, and first pelvis and toe clearance time (s). Clearing the end in training is
weaker than the evaluation gate, which also requires contacts, posture and a three-second hold.

A resumed retention run restores online and target networks, optimizer moments, random state,
counters, replay rows and sampling indices, and the parent path must match. Evaluation needs
only the actor and its saved task: no parent network, terrain tag or force signal.
