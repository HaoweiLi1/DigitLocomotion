# Python Package

[← Project](../README.md) · [Architecture](../docs/architecture.md)

The Python package combines simulation, reference generation, feedback control and learning.
Run its public commands with `python -m src`.

## Package map

| Path | Responsibility |
| :--- | :--- |
| [robot.py](robot.py) | Motor/passive order, limits, observations and quaternion conversions |
| [paths.py](paths.py) | Repository, configuration and model resource roots |
| [simulation/](simulation/README.md) | Physics, model mapping, reset and stepping |
| [reference/](reference/README.md) | ALIP/Fourier targets, balance and standing preparation |
| [control/](control/README.md) | Target tracking, speed and heading feedback |
| [learning/](learning/README.md) | Shared task, algorithms, metrics and checkpoints |
| [commands/](commands/README.md) | CLI options, experiment execution and reporting |
| [cli.py](cli.py), [__main__.py](__main__.py) | Public command dispatch |
| [experiments.py](experiments.py) | Shared job execution and JSON output |
| [walking.py](walking.py) | Load a gait, feedback controller or frozen policy |
| [provenance.py](provenance.py) | Input paths and sizes |
| [native/](native/README.md) | C++ sources, import bridge and compiled CMake extensions |

## Dependencies

```text
robot.py / paths.py
       └── simulation / reference / control
                       └── learning environment
                             └── commands / cli.py
```

Algorithms operate on numerical arrays. The environment owns simulator/task composition;
commands choose configurations and output locations. Each layer's README links the main files.

[Run the eight methods](../docs/flat-ground.md) · [State/action contracts](../docs/interfaces.md)
