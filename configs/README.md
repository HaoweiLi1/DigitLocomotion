# Walking settings

Pick a file in [controllers/](controllers) by the name used with `--method`.
For example, [alip-mpc.json](controllers/alip-mpc.json) selects a reference and
feedback gains, while [td3.json](controllers/td3.json) points to a trained policy.

| Preset | What [method_config](../src/walking.py) reads |
| --- | --- |
| `published` (default) | `control` and either `reference` with `feedback`, or `checkpoint` |
| `optimized` | Same settings with step width and selected speed anchors from `uneven_ground` |
| `demo` | `demo_control` or the [shared policy schedule](training/policy-schedule.json), plus `demo_checkpoint` when present |

For model-based methods, `reference` selects `alip-straight`, `fourier-straight`,
`pdpi` or `mpc`. The [push study](../scripts/push-adaptation/dispatch.py)
uses `adapted_checkpoint` for a separately trained policy when available.

To add a method, copy a method file within `controllers/` and use its new
filename without `.json` as the method name. Edit `control` for the published
gait and `uneven_ground.step_width_m` for the optimized step width.

For a one-off change, export the resolved control settings. Edit the JSON,
then supply it as the primary method's full `control` object.

```bash
python - <<'PYTHON'
import json
from pathlib import Path
from src.walking import method_config

control = method_config("td3")["control"]
Path("/tmp/td3-gait.json").write_text(json.dumps(control, indent=2))
PYTHON
python -m src run --method td3 --control-config /tmp/td3-gait.json --compare td3
```

The first panel uses the complete replacement, including its speed schedule.
The comparison uses the original controller settings. For an optimized
pair, export `method_config("td3", "optimized")["control"]` and add
`--preset optimized` to the command. The file replaces the primary control
object after preset selection. A standalone `Gait`
can use the PD file alone because it supplies its own timing.

| File | Purpose |
| --- | --- |
| [walking_pd.json](walking_pd.json) | Joint gains and support-leg compensation for standalone gaits |
| [fourier.json](fourier.json) | Fourier coefficients and starting pose |
| [feedback.json](feedback.json) | Default gains for low-level baselines and path feedback |
| [training/](training/README.md) | Speed schedules, fine-tuning and validation |
| [terrain/](terrain/README.md) | Courses, benchmark scenarios and custom height maps |

Checkpoint paths are relative to the project root. Training schedule paths
are relative to this directory. Custom lanes resolve their height grid beside
the terrain JSON.
