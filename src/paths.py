"""Project resources shared by simulators and command-line tools."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
MODELS = ROOT / "models"
DATA = ROOT / "data"
MEDIA = ROOT / "docs/media"
CHECKPOINTS = MODELS / "checkpoints"


def checkpoint_path(recorded: str) -> Path:
    """Resolve the original paths embedded in frozen policies and training snapshots."""
    path = Path(recorded)
    if path == Path("checkpoints/method-adaptation/td3-p2.pt"):
        return CHECKPOINTS / "auxiliary/td3-adapted.pt"
    if path.parts[:1] == ("checkpoints",):
        return CHECKPOINTS / path.relative_to("checkpoints")
    return ROOT / path


def feedback_config(name: str) -> dict:
    """Read one set of default feedback gains."""
    return json.loads((CONFIGS / "feedback.json").read_text())[name]
