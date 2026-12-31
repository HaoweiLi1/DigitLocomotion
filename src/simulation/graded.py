"""Seeded lanes for the graded traversal task. World XYZ and grid dimensions in metres."""

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

FAMILIES = ("field", "wave", "slope", "stairs", "blocks", "mixed")


def graded_config(settings: dict, family: str, level: int, seed: int, start: float) -> dict:
    """Resolve a paired lane, preserving random patterns across levels and mixed sections."""
    if family not in FAMILIES or level not in (1, 2, 3) or seed < 0:
        raise ValueError("Expected a graded family, level 1–3 and nonnegative seed")
    lane = dict(kind=family, start=start, width=settings["width"])
    if family == "mixed":
        parts = [_part(settings, kind, level, seed) for kind in ("field", "slope", "stairs")]
        return dict(lane, parts=parts, gap=settings["gap"])
    return lane | _part(settings, family, level, seed)


def _part(settings: dict, kind: str, level: int, seed: int) -> dict:
    """Choose one grade without changing fixed section dimensions."""
    part = {k: v[level - 1] if isinstance(v, list) else v for k, v in settings[kind].items()}
    if kind in ("field", "wave"):
        part.update(grid=settings["grid"], taper=settings["taper"])
    if kind in ("field", "wave", "blocks"):
        part["seed"] = seed
    return dict(part, kind=kind)


def _rng(c: dict) -> np.random.Generator:
    """Each sampled family occurs once, including the first field in a mixed lane."""
    return np.random.Generator(np.random.PCG64([c["seed"], FAMILIES.index(c["kind"]), 0]))


def _cells(span: float, size: float) -> int:
    """Return the number of whole cells spanning a positive dimension."""
    n = round(span / size)
    if n < 1 or not math.isclose(n * size, span):
        raise ValueError("Terrain dimensions must contain an integral number of cells")
    return n


def staggered_boxes(c: dict) -> list:
    """Return flat-based blocks in alternating rows clipped at the lane edges."""
    rng = _rng(c)
    size, width = c["cell"], c["width"]
    columns = _cells(width, size)
    boxes = []
    for i in range(c["rows"]):
        x = c["start"] + (i + .5) * size
        for j in range(columns + i % 2):
            y = (j - .5 * (i % 2)) * size
            lo, hi = max(y, 0.), min(y + size, width)
            boxes.append((x, (lo + hi - width) / 2, size / 2, (hi - lo) / 2,
                          rng.uniform(.5, 1.) * c["height"]))
    return boxes


@dataclass
class Relief:
    """Signed elevation samples with MuJoCo's positive-XY cell diagonals."""

    start: float
    length: float
    width: float
    grid: float
    heights: np.ndarray

    @classmethod
    def from_file(cls, file: str, grid: float, start: float) -> "Relief":
        """Load metre samples with increasing X columns, +Y rows and flat X seams."""
        if (not isinstance(file, str) or Path(file).suffix != ".npy"
                or any(type(v) not in (int, float) or not math.isfinite(v)
                       for v in (grid, start)) or grid <= 0 or start < 0.4):
            raise ValueError("Expected a .npy lane, positive grid and start >= 0.4 m")
        z = np.load(file, allow_pickle=False)
        if (not isinstance(z, np.ndarray) or z.ndim != 2 or z.dtype.kind not in "iuf"
                or z.shape[0] < 2 or z.shape[1] < 3):
            raise ValueError("Expected a real height grid with >= 2 rows and >= 3 columns")
        z = z.astype(np.float64, copy=False)
        if (not np.isfinite(z).all() or not 0 < np.ptp(z) < math.inf
                or z[:, [0, -1]].any()):
            raise ValueError("Expected finite nonconstant heights with zero end columns")
        rows, columns = z.shape
        return cls(start, (columns - 1) * grid, (rows - 1) * grid, grid, z)

    @classmethod
    def build(cls, c: dict) -> "Relief":
        """Taper a bilinear random lattice or longitudinal sine onto flat approaches."""
        rng = _rng(c)
        length, width, grid = c["length"], c["width"], c["grid"]
        x = np.linspace(0., length, _cells(length, grid) + 1)
        y = np.linspace(0., width, _cells(width, grid) + 1)
        if c["kind"] == "field":
            u = np.linspace(0., length, _cells(length, c["spacing"]) + 1)
            v = np.linspace(0., width, _cells(width, c["spacing"]) + 1)
            z = rng.uniform(-1., 1., (len(v), len(u)))
            z = ((z - z.min()) / np.ptp(z) - .5) * c["relief"]
            rows = np.array([np.interp(x, u, row) for row in z])
            z = np.array([np.interp(y, v, col) for col in rows.T]).T
        else:
            phase = rng.uniform(0., 2 * math.pi)
            line = c["amplitude"] * np.sin(2 * math.pi * x / c["wavelength"] + phase)
            z = np.tile(line, (len(y), 1))
        z *= np.minimum(1., np.minimum(x, length - x) / c["taper"])
        return cls(c["start"], length, width, grid, z)

    def surface(self, xy: np.ndarray, floor: np.ndarray) -> np.ndarray:
        """Interpolate the two collision triangles per cell, including signed troughs."""
        x = (xy[..., 0] - self.start) / self.grid
        y = (xy[..., 1] + self.width / 2) / self.grid
        z = self.heights
        ny, nx = z.shape
        inside = (0 <= x) & (x <= nx - 1) & (0 <= y) & (y <= ny - 1)
        if not np.any(inside):
            return floor
        i = np.clip(x.astype(int), 0, nx - 2)
        j = np.clip(y.astype(int), 0, ny - 2)
        u, v = x - i, y - j
        low, high = z[j, i], z[j + 1, i + 1]
        middle = np.where(u >= v, z[j, i + 1], z[j + 1, i])
        h = (1 - np.maximum(u, v)) * low + abs(u - v) * middle + np.minimum(u, v) * high
        return np.where(inside, h, floor)

    def add_geometry(self, root: ET.Element, ground: ET.Element, attributes: dict,
                     exit_length: float = 50.) -> None:
        """Replace the plane under the field with a finite approach and exit."""
        world = root.find("worldbody")
        end = self.start + self.length
        ground.set("type", "box")
        ground.set("pos", f"{self.start / 2 - 5} 0 -0.1")
        ground.set("size", f"{self.start / 2 + 5} 10 0.1")
        half = exit_length / 2
        ET.SubElement(world, "geom", **dict(ground.attrib, name="exit_floor",
                                           pos=f"{end + half} 0 -0.1", size=f"{half} 10 0.1"))
        rows, cols = self.heights.shape
        ET.SubElement(root.find("asset"), "hfield", name="lane", nrow=str(rows),
                      ncol=str(cols), size=f"{self.length/2} {self.width/2} "
                      f"{np.ptp(self.heights)} 0.1")
        ET.SubElement(world, "geom", name="terrain_field", hfield="lane",
                      pos=f"{self.start + self.length / 2} 0 {self.heights.min()}",
                      **dict(attributes, type="hfield"))
