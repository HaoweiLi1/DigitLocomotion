"""Compare eight Digit controllers on fixed commands, lateral pushes and measured terrain."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.motion import BLUE, INK, MUTED, NAMES, ORANGE, motion_clips, push_ticks
from scripts.verify import load_study, qualification, traversal_counts
from src.robot import quaternion_to_euler

COLORS = [BLUE] * 4 + [ORANGE] * 4
RULE = "#D5DADF"


def finish(fig: plt.Figure, path: Path) -> None:
    """Export a white figure for both GitHub themes."""
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def traces(xlabel: str, ylabel: str, xlim: tuple, ylim: tuple, ticks: list) -> tuple:
    """Use the same two rows, method order and scale as the film."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.85), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.15, hspace=.49, bottom=.18)
    for ax, name, color in zip(axes.flat, NAMES, COLORS):
        ax.set_title(name, color=color, weight="bold", fontsize=13, pad=9)
        ax.set(xlim=xlim, ylim=ylim, xticks=ticks)
    fig.supxlabel(xlabel, x=.51, y=.04, fontsize=13)
    fig.supylabel(ylabel, x=.062, fontsize=13)
    return fig, axes.flat


def speed_plot(folder: Path, flat: list) -> None:
    """Show signed 60 s speed errors in cm/s over six starts at each command."""
    targets = np.arange(1, 3.01, .25)
    fig, (means, spans) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True,
                                     gridspec_kw={"width_ratios": (2.3, 1), "wspace": .08})
    means.set(xlim=(-.5, 8.5), ylim=(7.5, -.5), xticks=range(9), yticks=range(8),
              xticklabels=[f"{x:g}" for x in targets], yticklabels=NAMES, xlabel="Command (m/s)")
    spans.set(xlim=(-5.3, 5.3), xticks=[-5, -2.5, 0, 2.5, 5], xlabel="Speed error (cm/s)")
    for ax, title in ((means, "Mean error by command (cm/s)"), (spans, "Range over 54 trials")):
        ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=14)
        ax.tick_params(length=0, pad=7)
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.axhline(3.5, color=RULE, lw=1)
    for x in (-5, 0, 5):
        spans.axvline(x, color=MUTED, ls="--" if x else "-", lw=1)
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        errors = np.array([[100 * (r["mean_m_s"] - target) for r in flat
                            if r["method"] == name.lower() and r["profile"] == f"{target:g}"]
                           for target in targets])
        for j, value in enumerate(errors.mean(axis=1)):
            alpha = .05 + .68 * abs(value) / 5
            means.add_patch(plt.Rectangle((j - .49, i - .48), .98, .96, fc=color, alpha=alpha))
            label = f"{value:+.1f}" if abs(value) >= .05 else "0.0"
            means.text(j, i, label, color=INK, ha="center", va="center", fontsize=11)
        spans.hlines(i, errors.min(), errors.max(), color=color, lw=2)
        spans.scatter(errors, np.full(errors.shape, i), s=26, color=color, alpha=.75)
    finish(fig, folder / "speed.png")


def push_plot(folder: Path, push: list, clips: dict) -> None:
    """Align lateral displacement by force onset at phase 0.7 on left support."""
    fig, axes = traces("Time from push onset (s)", "Lateral shift (cm)", (-1.5, 2.5),
                       (-5, 17), [-1, 0, 1, 2])
    onset = push_ticks(push)
    for ax, name, color in zip(axes, NAMES, COLORS):
        start = onset[name.lower()]
        y = clips[name]["push100"][start - 75:start + 126, 1]
        ax.axvspan(0, .1, color=INK, alpha=.18, lw=0)
        ax.plot(np.arange(-75, 126) / 50, (y - y[0]) * 100, color=color)
    finish(fig, folder / "push.png")


def terrain_plot(folder: Path, terrain: list) -> None:
    """Compare peak absolute heading per terrain over the two level B starts."""
    fig, axes = plt.subplots(1, 6, figsize=(12, 3.9), sharey=True)
    fig.subplots_adjust(wspace=.30, bottom=.22)
    kinds = ("wave", "blocks", "slope", "stairs", "field", "mixed")
    labels = ("Waves", "Blocks", "Ramp", "Stairs", "Rough", "Mixed")
    for ax, key, title in zip(axes, kinds, labels):
        for i, name in enumerate(NAMES):
            values = [float(r["heading_rad"]) for r in terrain if r["profile"] == "B"
                      and r["family"] == key and r["method"] == name.lower()]
            ax.hlines(i, 0, max(values), color=COLORS[i], lw=2)
            ax.scatter(values, [i, i], s=48, color=COLORS[i], edgecolor="white", lw=.6, zorder=3)
        ax.set(yticks=range(8), yticklabels=NAMES, ylim=(7.55, -.55), xlim=(0, .20),
               xticks=[0, .1, .2], xticklabels=["0", "0.1", "0.2"])
        ax.set_title(title, weight="bold", fontsize=13, pad=10)
    fig.supxlabel("Peak absolute yaw (rad)", x=.51, y=.04, fontsize=13)
    finish(fig, folder / "terrain.png")


def heading(folder: Path, clips: dict, cases: dict) -> None:
    """Plot the optimized rough-ground trial up to the final pose of each controller."""
    fig, axes = traces("Trial time (s)", "Absolute yaw (rad)", (6.4, 14.4), (0, .32),
                       [7, 9, 11, 13])
    for ax, name, color in zip(axes, NAMES, COLORS):
        poses = clips[name]["rough"]
        yaw = [abs(quaternion_to_euler(*p[3:7])[2]) for p in poses]
        time = 6.4 + np.arange(len(yaw)) / 50
        ax.axhline(.2, ls="--", color=MUTED, lw=1.4)
        row = cases["optimized", name.lower(), 3300002305, 3400002301]
        if row["termination"]:
            time[-1] = float(row["time_s"])
            ax.scatter(time[-1], yaw[-1], marker="x", color=INK, s=55, zorder=3)
            ax.text(.47, .15, "Stop", color=MUTED, transform=ax.transAxes)
        if row["first_violation"] == "heading":
            ax.scatter(float(row["first_violation_s"]), .2, color=INK, marker="x", s=55, zorder=3)
        ax.plot(time, yaw, color=color)
    finish(fig, folder / "heading.png")


def counts(folder: Path, cases: dict) -> None:
    """Pair each controller's gait settings on the same twelve uneven-ground trials."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    fig.subplots_adjust(wspace=.16, top=.79, bottom=.18)
    for ax, label in zip(axes, ("Passes out of 12 trials", "Mean peak absolute yaw (rad)")):
        ax.set(yticks=range(8), yticklabels=NAMES, ylim=(7.6, -.6), xlabel=label)
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        scores, peaks = [], []
        for gait in ("original", "optimized"):
            scores.append(traversal_counts(cases, gait, [name.lower()])[0])
            peaks.append(np.mean([float(row["heading_rad"]) for (g, method, *_), row
                                  in cases.items() if g == gait and method == name.lower()]))
        for ax, x in zip(axes, (scores, peaks)):
            ax.plot(x, [i, i], color=color)
            ax.scatter(x, [i, i], facecolors=["white", color], edgecolors=color,
                       lw=2, s=85, zorder=3)
    axes[0].set(xticks=range(7, 13), xlim=(6.6, 12.4))
    for label, fill in (("Original gait", "white"), ("Optimized gait", MUTED)):
        axes[0].scatter([], [], facecolor=fill, edgecolor=MUTED, lw=2, s=72, label=label)
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(.52, .98))
    finish(fig, folder / "gaits.png")


def main() -> None:
    """Build the walking and terrain plots in a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True)
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y", "grid.color": RULE,
        "grid.linewidth": .7, "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
        "axes.labelcolor": INK, "text.color": INK, "font.size": 12, "lines.linewidth": 2,
    })
    plan, cases = load_study()
    flat, push, terrain = qualification(plan)
    clips = motion_clips()
    speed_plot(folder, flat)
    push_plot(folder, push, clips)
    terrain_plot(folder, terrain)
    counts(folder, cases)
    heading(folder, clips, cases)


if __name__ == "__main__":
    main()
