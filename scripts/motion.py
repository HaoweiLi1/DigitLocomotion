"""Shared controller colors and measured 50 Hz poses for the plots and film."""

import numpy as np

from src.paths import MEDIA

BLUE, ORANGE = "#2166A1", "#D45B10"
INK, MUTED = "#202A34", "#53606C"
POSES = MEDIA / "poses"
NAMES = ("ALIP-FB", "Fourier-LIP", "ALIP-PDPI", "ALIP-MPC", "PPO", "DDPG", "TD3", "SAC")


def motion_clips() -> dict[str, dict[str, np.ndarray]]:
    """Group archived qualification and rough-ground trials by controller."""
    names = {n.lower(): n for n in NAMES}
    clips = {name: {} for name in NAMES}
    for filename in ("comparison", "courses"):
        path = POSES / f"{filename}.npz"
        with np.load(path) as data:
            for key in data:
                method, task = key.rsplit("-", 1)
                clips[names[method]][task] = data[key]
    with np.load(POSES / "qualification.npz") as data:
        clips["TD3"].update(data)
    return clips


def push_ticks(records: list) -> dict[str, int]:
    """Return pulse onset in 50 Hz ticks relative to the 8 s clip start."""
    return {r["row"]: round((float(r["push_start_s"]) - 8) * 50)
            for r in records if "s101|left|p0.7|left|f100" in r["key"]}
