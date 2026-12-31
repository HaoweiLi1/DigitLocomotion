# Frozen policies

`python -m src run --method td3` loads the published TD3 actor and gait.
The optimized preset changes gait parameters and keeps the actor fixed.
Use `--rl-off` to compare against the same gait with zero corrections.

| Policy | Published weights | Controller |
| --- | --- | --- |
| PPO | [ppo.pt](ppo.pt) | [ppo.json](../../configs/controllers/ppo.json) |
| DDPG | [ddpg.pt](ddpg.pt) | [ddpg.json](../../configs/controllers/ddpg.json) |
| TD3 | [td3.pt](td3.pt) | [td3.json](../../configs/controllers/td3.json) |
| SAC | [sac.pt](sac.pt) | [sac.json](../../configs/controllers/sac.json) |

[Auxiliary weights](auxiliary) support the demo (`*-flat`), push comparisons
(`*-push`, `*-adapted`), [training schedules](../../configs/training/README.md)
and low-speed tests (`*-slow`).
