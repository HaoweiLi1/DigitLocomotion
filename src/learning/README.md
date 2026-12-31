# Learning & Evaluation

[← Package](../README.md) · [Training guide](../../docs/training.md) · [Selected policies](../../docs/flat-ground.md)

The environment combines physics, references and feedback. Numerical agents consume observations
and return residual actions; shared rollout code records all eight methods with the same fields.

| File | Responsibility |
| :--- | :--- |
| [trainer.py](trainer.py) | Serial and parallel execution, validation, checkpoint timing and reports |
| [env.py](env.py) | Task composition, actions, rewards and episode boundaries |
| [baselines.py](baselines.py) | Non-RL adapters, feedback state and the scheduled policy task |
| [ppo.py](ppo.py) | PPO policy/value networks and updates |
| [ddpg.py](ddpg.py), [td3.py](td3.py), [sac.py](sac.py) | Off-policy agents, replay and updates |
| [checkpoint.py](checkpoint.py) | Saved task, actor initialization and training restoration |
| [features.py](features.py), [policies.py](policies.py) | Feature layouts and frozen-policy loading |
| [rollout.py](rollout.py) | Step reports, episode measurements and time/cycle aggregation |
| [workers.py](workers.py) | Environment processes for parallel collection and validation |
| [evaluation.py](evaluation.py), [validation.py](validation.py) | Aggregation and frozen candidate selection |
| [curriculum.py](curriculum.py) | Training stages, scene blocks and scenario resolution |
| [retention.py](retention.py) | Stratified joint replay and the frozen-parent action penalty |
| [perturbations.py](perturbations.py) | Phase-timed external forces |
| [gymnasium_env.py](gymnasium_env.py) | Gymnasium `reset` / `step` adapter |
| [plots.py](plots.py) | Training score figures |

## Episode semantics

Time limits truncate and bootstrap. Physical and classified control failures terminate.
PPO advantage recursion stops at reset. Every episode initializes its reference and feedback state.
Evaluation loads the saved task and frozen actor; training continuation uses a complete
`training_latest.pt` snapshot.

The scheduled speed task supports the original two-action actors, the independent
hip and knee experiment and the [combined layout](../../docs/interfaces.md#combined-residual-task). The checkpoint stores the action layout;
the four-action layout adds joint targets before PD tracking.

[Observation and action layout](../../docs/interfaces.md) ·
[Result fields](../../docs/interfaces.md#episode-reports)

Scheduled tasks accept collision courses without changing their policy observations.
Only the fall check uses local ground height on these tasks. The older `terrain-v4`
policy retains its height scan.

The independent combined schedule keeps all four stages for DDPG, TD3 and SAC.
The deterministic mean starts at zero while hidden weights remain trainable.
Replay fill uses the noisy policy from the first decision. An episode-eight
training snapshot preserves the sampled actions and rewards for comparison.

Only the [retention schedule](../../configs/training/retention.json) uses the parent penalty and the
decision-local heading cost, and truncates training after the continuous exit hold.
