"""Seeded box courses, ramps and stairs with exact world-frame surface heights (metres)."""

import json
import math
import numbers
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from src.simulation.graded import Relief, staggered_boxes

# Required fields of the ramp and stair courses; `start` and `width` default as for boxes.
COURSE_FIELDS = dict(
    slope=("angle_deg", "length", "plateau", "descend"),
    stairs=("rise", "tread", "steps", "plateau", "descend"),
)


def read_terrain(path: Path) -> dict:
    """Load standalone terrain geometry from a JSON file."""
    return resolve_terrain(json.loads(path.read_text()), path.parent)


def resolve_terrain(config: dict, directory: Path) -> dict:
    """Resolve a height grid relative to the file that declares it before copying a scenario."""
    if not isinstance(config, dict):
        raise ValueError("Expected a terrain JSON object")
    if config.get("kind") == "heightfield":
        if set(config) != {"kind", "file", "grid", "start"} or not isinstance(config["file"], str):
            raise ValueError("Heightfield requires file, grid and start")
        return dict(config, file=str((directory / config["file"]).resolve()))
    return config


class ModelLoadError(ValueError):
    """MuJoCo rejected the input before simulation began."""


class Terrain:
    """A flat apron followed by a course of solid surfaces; all surfaces have real collision.

    `bars` and `rough` place seeded boxes over `length`. `slope` climbs a ramp inclined at
    `angle_deg` over the horizontal `length`; `stairs` climbs `steps` risers of height `rise`
    separated by treads of depth `tread`. Both continue with a level `plateau` and, with
    `descend`, a mirrored ramp or flight back to the floor. Every course begins at world x
    `start` and spans `width` centred on y = 0.

    `boxes` rows are (x, y, half_x, half_y, height) of axis-aligned boxes standing on the
    floor. `ramps` rows are (x0, x1, y, half_y, z0, z1): an inclined plane rising from z0 at
    x0 to z1 at x1, uniform across its width.

    The height map is privileged simulator information, not a perception implementation.
    Positive heights preserve the original floor, including the flat spaces between bars.
    """

    def __init__(self, config: dict | None = None) -> None:
        """Build world collision surfaces and the corresponding section intervals in metres."""
        config = dict(config or {})
        ramps = []
        self.relief = None
        self.sections = []
        if config.get("kind") == "mixed":
            if set(config) != {"kind", "parts", "start", "width", "gap"}:
                raise ValueError("Mixed course requires parts, start, width and gap")
            x, gap = config["start"], config["gap"]
            if not math.isfinite(gap) or gap < 0 or not config["parts"]:
                raise ValueError("Expected nonnegative gap and nonempty course")
            boxes = []
            self.config = config
            for part in config["parts"]:
                if part.get("kind") not in ("rough", "slope", "stairs", "field"):
                    raise ValueError("Unsupported mixed course section")
                section = Terrain(dict(part, start=x, width=config["width"]))
                if section.relief:
                    if self.sections:
                        raise ValueError("A height field must start the mixed course")
                    self.relief = section.relief
                boxes.extend(section.boxes)
                ramps.extend(section.ramps)
                self.sections.extend(section.sections)
                x = section.end + gap
        elif config.get("kind") == "heightfield":
            self.config = config
            self.relief = Relief.from_file(config["file"], config["grid"], config["start"])
            boxes = []
        elif config.get("kind") in ("field", "wave", "blocks"):
            self.config = config
            if config["kind"] == "blocks":
                boxes = staggered_boxes(config)
            else:
                self.relief = Relief.build(config)
                boxes = []
        elif config.get("kind") in COURSE_FIELDS:
            self.config, boxes, ramps = _course(config)
        else:
            self.config, boxes = _box_course(config)
        self.boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
        self.ramps = np.asarray(ramps, dtype=np.float64).reshape(-1, 6)
        edges = [*(self.boxes[:, 0] + self.boxes[:, 2]), *self.ramps[:, 1]]
        if self.relief:
            edges.append(self.relief.start + self.relief.length)
        self.end = float(max(edges)) if edges else 0.0
        c = self.config
        kind, start = c["kind"], c["start"]
        if kind in COURSE_FIELDS:
            top = start + (c["length"] if kind == "slope" else (c["steps"] - 1) * c["tread"])
            self.sections.append((kind + "-up", start, top))
            if c["plateau"]:
                self.sections.append((kind + "-top", top, top + c["plateau"]))
            if c["descend"]:
                self.sections.append((kind + "-down", top + c["plateau"], self.end))
        elif kind in ("rough", "bars", "field", "wave", "blocks", "heightfield"):
            self.sections.append((kind, start, self.end))

    def input_files(self, path: Path | None) -> list[Path]:
        """List user terrain sources for the command provenance record."""
        files = [path] if path else []
        if self.config["kind"] == "heightfield":
            files.append(Path(self.config["file"]))
        return files

    @property
    def flat(self) -> bool:
        """True when the course adds no geometry, so the model file is used as compiled."""
        return self.relief is None and not len(self.boxes) and not len(self.ramps)

    @staticmethod
    def _points(xy) -> np.ndarray:
        """Validate the trailing world XY coordinates."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape[-1:] != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected finite world XY points")
        return xy

    def height(self, xy: np.ndarray) -> np.ndarray:
        """Return the collision top at (..., 2) world XY, including signed relief."""
        xy = self._points(xy)
        top = np.zeros(xy.shape[:-1])
        if len(self.boxes):
            inside = np.all(
                abs(xy[..., None, :] - self.boxes[:, :2]) <= self.boxes[:, 2:4], axis=-1
            )
            top = np.max(np.where(inside, self.boxes[:, 4], 0.0), axis=-1)
        if len(self.ramps):
            x0, x1, y, half_y, z0, z1 = self.ramps.T
            x = xy[..., None, 0]
            inside = (x0 <= x) & (x <= x1) & (abs(xy[..., None, 1] - y) <= half_y)
            surface = z0 + (x - x0) * ((z1 - z0) / (x1 - x0))
            top = np.maximum(top, np.max(np.where(inside, surface, 0.0), axis=-1))
        return self.relief.surface(xy, top) if self.relief else top

    def load_model(self, path: Path, exit_length: float = 50.) -> mujoco.MjModel:
        """Compile the supported MJCF with additional world geoms, without editing robot assets."""
        if self.flat:
            try:
                return mujoco.MjModel.from_xml_path(str(path))
            except ValueError as exc:
                raise ModelLoadError(str(exc)) from exc
        root = ET.parse(path).getroot()
        compiler = root.find("compiler")
        for name in ("meshdir", "texturedir"):
            compiler.set(name, str((path.parent / compiler.get(name, "")).resolve()))
        world = root.find("worldbody")
        ground = world.find("geom[@name='ground']")
        if ground is None:
            raise ValueError("Terrain requires the supported model's ground geom")
        attributes = dict(
            type="box", rgba="0.45 0.5 0.35 1", group="5",
            **{key: ground.get(key) for key in ("conaffinity", "condim", "friction", "priority")},
        )
        for i, (x, y, hx, hy, h) in enumerate(self.boxes):
            ET.SubElement(
                world, "geom", name=f"terrain_{i}", size=f"{hx} {hy} {h / 2}",
                pos=f"{x} {y} {h / 2}", **attributes,
            )
        for i, (x0, x1, y, hy, z0, z1) in enumerate(self.ramps, start=len(self.boxes)):
            # A box pitched about world y whose top face is the ramp. Its thickness puts the
            # lower corner of the high end on the floor, so the ramp is solid down to the
            # floor; both end faces lean outward below the adjacent floor or plateau.
            angle = math.atan2(z1 - z0, x1 - x0)
            thickness = max(z0, z1) / math.cos(angle)
            ET.SubElement(
                world, "geom", name=f"terrain_{i}",
                size=f"{math.hypot(x1 - x0, z1 - z0) / 2} {hy} {thickness / 2}",
                pos=(f"{(x0 + x1) / 2 + thickness / 2 * math.sin(angle)} {y} "
                     f"{(z0 + z1) / 2 - thickness / 2 * math.cos(angle)}"),
                quat=f"{math.cos(angle / 2)} 0 {-math.sin(angle / 2)} 0", **attributes,
            )
        if self.relief:
            self.relief.add_geometry(root, ground, attributes, exit_length)
        try:
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        except ValueError as exc:
            raise ModelLoadError(str(exc)) from exc
        if self.relief:
            z = self.relief.heights
            field = model.hfield("lane")
            offset = int(field.adr[0])
            model.hfield_data[offset:offset + z.size] = (z.ravel() - z.min()) / np.ptp(z)
        return model


def _box_course(config: dict) -> tuple[dict, list]:
    """Return the filled configuration and boxes of a flat, bar or rough course."""
    defaults = dict(
        kind="flat", height=0.0, start=0.6, length=2.4, width=1.6, spacing=0.4, seed=0
    )
    if config.keys() - defaults.keys():
        raise ValueError("Unknown terrain configuration field")
    c = {**defaults, **config}
    if c["kind"] not in ("flat", "bars", "rough"):
        raise ValueError("Terrain kind must be flat, bars, rough, slope or stairs")
    if not isinstance(c["seed"], int) or c["seed"] < 0:
        raise ValueError("Terrain seed must be a nonnegative integer")
    if not all(np.isfinite(c[k]) for k in ("height", "start", "length", "width", "spacing")):
        raise ValueError("Terrain dimensions must be finite")
    if (
        not 0 <= c["height"] <= 0.2
        or c["start"] < 0.4
        or min(c["length"], c["width"], c["spacing"]) <= 0
    ):
        raise ValueError("Invalid terrain dimensions or unsafe initial apron")
    if c["kind"] != "flat" and c["height"] <= 0:
        raise ValueError("Non-flat terrain requires positive height")
    if c["kind"] == "flat" and c["height"] != 0:
        raise ValueError("Flat terrain requires zero height")
    rng = np.random.default_rng(c["seed"])
    boxes = []
    if c["kind"] != "flat":
        nx = max(1, int(np.ceil(c["length"] / c["spacing"])))
        dx = c["length"] / nx
        ny = 1 if c["kind"] == "bars" else max(1, int(np.ceil(c["width"] / 0.2)))
        dy = c["width"] / ny
        for i in range(nx):
            for j in range(ny):
                width = min(0.12, dx) if c["kind"] == "bars" else dx
                h = c["height"] * rng.uniform(0.5, 1.0)
                x = c["start"] + i * dx + width / 2
                y = -c["width"] / 2 + (j + 0.5) * dy
                boxes.append((x, y, width / 2, dy / 2, h))
    return c, boxes


def _course(config: dict) -> tuple[dict, list, list]:
    """Return the filled configuration, boxes and ramps of a slope or stair course."""
    kind = config["kind"]
    fields = COURSE_FIELDS[kind]
    unknown = sorted(config.keys() - {"kind", "start", "width", *fields})
    if unknown:
        raise ValueError(f"Unknown {kind} terrain field: {', '.join(unknown)}")
    if not set(fields) <= config.keys():
        raise ValueError(f"{kind.capitalize()} terrain requires {', '.join(fields)}")
    c = dict(kind=kind, **{key: config[key] for key in fields},
             start=config.get("start", 0.6), width=config.get("width", 1.6))
    dimensions = [value for key, value in c.items() if key not in ("kind", "steps", "descend")]
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v)
           for v in dimensions):
        raise ValueError("Terrain dimensions must be finite numbers")
    if not isinstance(c["descend"], bool):
        raise ValueError("Terrain descend must be true or false")
    if c["start"] < 0.4 or c["width"] <= 0 or c["plateau"] < 0:
        raise ValueError("Invalid terrain dimensions or unsafe initial apron")
    if c["plateau"] == 0 and (kind == "stairs" or not c["descend"]):
        raise ValueError("Stairs, and a slope without descent, require a positive plateau")
    half_y = c["width"] / 2
    if kind == "slope":
        if not 0 < c["angle_deg"] <= 20 or c["length"] <= 0:
            raise ValueError("Slope terrain requires 0 < angle_deg <= 20 and a positive length")
        top = c["length"] * math.tan(math.radians(c["angle_deg"]))
        x1 = c["start"] + c["length"]
        x2 = x1 + c["plateau"]
        ramps = [(c["start"], x1, 0.0, half_y, 0.0, top)]
        boxes = [((x1 + x2) / 2, 0.0, c["plateau"] / 2, half_y, top)] if c["plateau"] else []
        if c["descend"]:
            ramps.append((x2, x2 + c["length"], 0.0, half_y, top, 0.0))
        return c, boxes, ramps
    steps = c["steps"]
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral) or steps < 1:
        raise ValueError("Stair terrain requires an integer number of steps, at least 1")
    if not 0 < c["rise"] <= 0.2 or c["tread"] < 0.2:
        raise ValueError("Stair terrain requires 0 < rise <= 0.2 m and tread >= 0.2 m")
    # Nested boxes: box k starts at riser k and reaches the end of the top plateau, or the
    # mirrored riser of the descent, so neighbouring steps share no rounded boundary.
    top_end = c["start"] + (steps - 1) * c["tread"] + c["plateau"]
    boxes = []
    for k in range(steps):
        x0 = c["start"] + k * c["tread"]
        x1 = top_end + (steps - 1 - k) * c["tread"] if c["descend"] else top_end
        boxes.append(((x0 + x1) / 2, 0.0, (x1 - x0) / 2, half_y, (k + 1) * c["rise"]))
    return c, boxes, []


def traversal_config(settings: dict, kind: str, seed: int, start: float) -> dict:
    """Select one physical traversal course at world X in metres, with seeded tiles."""
    parts = [part.copy() for part in settings["parts"]]
    parts[0]["seed"] = seed
    if kind == "mixed":
        return dict(settings, kind=kind, parts=parts, start=start)
    name = kind.removeprefix("intro-")
    part = next(p for p in parts if p["kind"] == name)
    if kind.startswith("intro-"):
        part["height" if name == "rough" else "angle_deg"] *= .5
    return dict(part, start=start, width=settings["width"])
