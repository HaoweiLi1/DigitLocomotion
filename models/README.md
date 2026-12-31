# Robot Models

[← Project](../README.md) · [Simulation](../src/simulation/README.md) · [Model credits](digit/README.md#credits-and-terms)

[digit/](digit/README.md) contains the Digit MuJoCo/URDF descriptions and visual/collision meshes.
The maintained locomotion pipeline uses the arm-fixed MuJoCo model.

[paths.py](../src/paths.py) resolves the model directory. The simulator maps joint and
actuator names and reads effective bounds from the loaded model. Each run's provenance records
the selected model and its identity.

[Checkpoints](checkpoints/README.md) contains the frozen PPO, DDPG, TD3 and SAC policies.
