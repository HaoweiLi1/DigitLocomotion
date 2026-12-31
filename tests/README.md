# Tests

[← Project](../README.md) · [Installation](../install/README.md)

Python and native tests cover algorithms, model mappings, controller equations and CLI behavior.
Run them from the repository root in the project Conda environment after the native build.

## Choose a check

| Change | Check |
| :--- | :--- |
| Python implementation | Affected pytest files and configured Ruff rules |
| Native controller / bindings | CTest and the relevant Python model tests |
| Cross-layer behavior | Full `check` workflow |
| Documentation | Relative links, anchors, rendered figures and whitespace |

```bash
# Focused suites
python -m pytest tests/commands/test_evaluation.py -q -k "walker or planner or walking_extensions or stateful_controller or surface_benchmark"
python -m pytest tests/learning/test_reward.py -q
ctest --test-dir build --output-on-failure --no-tests=error
ruff check --select E4,E7,E9,F src tests

# Full workflow: native/Python suites and simulation/training/evaluation checks
PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m src check --output outputs/checks-01
```

The full workflow already includes the individual suites and covers mechanics, not policy performance.
See the [flat-ground criteria](../docs/flat-ground.md#core-acceptance) and
[traversal criteria](../data/README.md#traversal-criteria) for performance checks. The optional
`--gui` checks launch viewers through `xvfb-run` and require Xvfb and `xauth`.

## Test map

Each directory mirrors the layer of `src/` whose behavior it checks. A new test goes into the
module of its topic; a new module is added only for a new topic.

| Directory | Module | Coverage |
| :--- | :--- | :--- |
| `simulation/` | `test_model_mapping.py` | Supported model, joint mapping and drive speed envelope |
| | `test_terrain.py` | Course contacts, signed surfaces, terrain task and benchmark |
| `reference/` | `test_fourier.py` | Fourier closure balance and support coordination |
| | `test_startup.py` | Smooth startup and the transition into walking |
| | `test_reach_saturation.py` | Reach saturation in ALIP and coordinated Fourier walking |
| `control/` | `test_straight.py` | Straight-line feedback and the original baselines |
| | `test_classical.py` | Classical contact control and its speed feedback configuration |
| | `test_contact_yaw.py` | Contact loads, hip-yaw allocation and frozen controller overrides |
| `learning/` | `test_learning.py`, `test_ddpg.py`, `test_ppo.py`, `test_offpolicy.py`, `test_methods.py` | Numerical learning algorithms |
| | `test_env.py`, `test_tasks.py`, `test_reward.py` | Environment adapters, task versions, rewards and measurement windows |
| | `test_speed_schedule.py`, `test_model_variation.py` | Speed schedules, the scheduled policy task and model variation |
| | `test_checkpoint.py`, `test_rollout.py` | Checkpoints and episode rollout |
| `commands/` | `test_functional.py`, `test_simulation_commands.py` | CLI and API integration |
| | `test_training.py`, `test_evaluation.py` | Training, independent stage continuation and frozen evaluation |
| | `test_push.py`, `test_replay.py` | Phase and surface triggers, signed impulses, scoring and replay |
| `tests/` | [native_contracts.cpp](native_contracts.cpp) | Kinematics, buffer/IK interfaces, trajectories and QPs |
| [data/](data/README.md) | — | Numerical fixtures and test-only gait files |
