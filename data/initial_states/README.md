# Initial States

[← Data](../README.md) · [Simulation](../../src/simulation/README.md)

| File | Origin / use |
| :--- | :--- |
| [standing.txt](standing.txt) | Simulation-generated standing configuration; default reset pose |
| [standing_velocity.txt](standing_velocity.txt) | Velocity from the standing recovery simulation |
| [comment_pose.txt](comment_pose.txt) | Pose transcribed from original source comments |

The default Digit model loads `standing.txt` unless you supply `--qpos`. Velocity defaults to zero.
Custom models start at their own `qpos0`. Supply both vectors explicitly
with `simulate --qpos PATH --qvel PATH` when replaying another initial state.
