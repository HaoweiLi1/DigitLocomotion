# Simulation Layer

[← Package](../README.md) · [Robot assets](../../models/README.md) · [Interfaces](../../docs/interfaces.md)

This layer loads models, maps coordinates, initializes state and integrates actuator effort.
MuJoCo executes locomotion; PyBullet supports model and passive-dynamics checks.

| File | Responsibility |
| :--- | :--- |
| [mujoco.py](mujoco.py) | MuJoCo loading, reset, actuator mapping and torque-driven stepping |
| [bullet.py](bullet.py) | PyBullet model checks and tracking diagnostics |
| [mapping.py](mapping.py) | Backend/model coordinate mappings |
| [contacts.py](contacts.py) | Ground loads and unexpected contact pairs |
| [terrain.py](terrain.py) | Terrain geometry, courses and world-frame height maps |
| [graded.py](graded.py) | Graded lanes: signed fields, waves and staggered blocks |

## State and timing

The default physics interval is 0.0005 s. Policy timing is the physics interval multiplied by
`action_repeat`. MuJoCo and PyBullet quaternion order is converted explicitly at the bridge.
Model limits supplement the shared declarations in [robot.py](../robot.py).

[Initial states](../../data/initial_states/README.md) · [Model mappings and tests](../../tests/README.md)

Torque-driven MuJoCo stepping checks a joint-output speed limit on every loaded Digit
drive. The limits are the URDF joint velocity limits recorded as `WALKING_SPEED_LIMITS` in
`robot.py`: 12.15 rad/s for hip roll and yaw, 8.5 for hip pitch, 8.5085 for the knee and
11.5 for the toe drives. A physics tick that would leave a drive above its limit is
rejected. The simulation keeps the last accepted integration state and the episode stops
with reason `motor_speed_limit`. The failure message includes the rejected trial speed.
`peak_motor_speed_rad_s` records accepted physics-tick maxima by joint. Braking near the
limits belongs to the [control layer](../control/README.md#speed-envelope).
`step_passive` advances one tick with every drive unpowered, outside the drive speed rule;
replay video uses it after an episode has ended.
The physics backend uses the repository's Digit v3 assets. The compiled flat-ground model
takes 250 MB, and a process that compiles it keeps about 0.9 GB resident. Inside
`shared_flat_models()` every flat-ground simulation of one model file uses the same compiled
model, and processes forked there share it; stepping never writes the model.

`MujocoSimulation(variation=...)` applies a
[model variation](../../docs/interfaces.md#model-variation): it scales body masses and
inertias, adds a payload at the `base` centre of mass, sets the ground and terrain-box sliding
friction, and recomputes the mass-derived model constants with `mj_setConst`. A varied
simulation edits its own copy of a shared model.

Scheduled controllers can walk on physical courses without a terrain scan.
`Terrain` builds slopes, stairs and mixed sections from [course dimensions](../../configs/terrain/README.md).
Its sections give the world X intervals in metres for checking loaded contacts.

Row-major height samples of a graded lane run from negative to positive Y and columns
increase with X. The floor ends at the entry of a heightfield and resumes at its exit.

`ExitPlane` checks the pelvis and both toe-roll bodies at the end of each accepted tick.
MuJoCo Euler leaves body positions at the start of the tick. Once the pelvis crosses, the
observer computes toe positions from the updated joint coordinates in separate data.
Contact forces still describe the integrated interval. Neither query advances the simulation.
