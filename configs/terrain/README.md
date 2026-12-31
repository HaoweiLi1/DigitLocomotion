# Terrain Courses & Curriculum

[← Configurations](../README.md) · [Training](../../docs/training.md) · [Weights](../../models/checkpoints/README.md)

Course geometry is built by [terrain.py](../../src/simulation/terrain.py) and
[graded.py](../../src/simulation/graded.py). Scheduled policies never observe it.

| File | Contents |
| :--- | :--- |
| [traversal.json](traversal.json) | Basic courses, level L0 |
| [graded.json](graded.json) | Graded courses, L1–L3 |
| [adaptation.json](adaptation.json) | Intermediate profiles A and B |

The optional height-conditioned terrain-v4 task uses a separate set.

| File | Contents |
| :--- | :--- |
| [curriculum-v4.json](curriculum-v4.json) | Training stages and terrain distributions |
| [validation-v4.json](validation-v4.json) | Candidate-selection course set |
| [scenarios.json](scenarios.json) | Flat, bar and rough test scenarios for frozen actors |

The six names select low-speed tests at 0.2 or 0.3 m/s. Bars and rough
surfaces require a trained `terrain-v4` checkpoint. The two flat cases also
accept [low-speed policies](../../models/checkpoints/auxiliary). For example,

```bash
python -m src benchmark --checkpoint td3 models/checkpoints/auxiliary/td3-slow.pt \
  --scenario flat-0.2mps --seeds 91737 --episodes 1 --output outputs/slow-flat
```

Pass a single scenario JSON for other speeds or controllers.
See [benchmark checks](../../docs/training.md#benchmark-checks).

In all three course files lengths, heights, relief (peak to valley), amplitude, wavelength, spacing and
gaps are metres and angles are degrees. Rows and steps are counts, and `descend` adds the mirrored
descent. Arrays list levels L1–L3, or profiles A and B.

## Custom lane

Run the Python snippet from the root and save the JSON beside the array.
Use the JSON with `--terrain-config` for built-in gaits or a Python planner.

```python
from pathlib import Path

import numpy as np

z = np.zeros((41, 81), dtype=np.float64)
z[10:24, 15:30] = 0.02
z[18:32, 50:65] = -0.01
folder = Path("outputs/demo-input")
folder.mkdir(parents=True)
np.save(folder / "lane.npy", z)
```

`outputs/demo-input/lane.json`

```json
{"kind": "heightfield", "file": "lane.npy", "grid": 0.05, "start": 7.0}
```

Both `run` and `replay` resolve `lane.npy` relative to the JSON passed to
`--terrain-config`. For `benchmark --scenario`, place the same object under
`terrain_config` and use a path relative to the scenario JSON.

Provide at least two rows and three columns
of finite real heights in metres with nonzero relief and zero end columns.
Columns advance along +X from `start` (at least 0.4 m). Rows advance along +Y
about zero. The positive spacing `grid` is in metres on both axes.
Use a grid wide enough for both feet and any lateral drift. There is no
ground beside the lane between the approach and exit floors.
This example covers X from 7 to 11 m and Y from −1 to 1 m. Collision and
fall checks use the same triangles. The policy gets no extra observations.
The effective configuration records dimensions and origin. Provenance records
the lane and grid paths. The flat exit extends at least 50 m and grows with
the requested speed and duration. Use one lane without overhangs or vertical risers.
