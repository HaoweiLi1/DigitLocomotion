"""Render eight 50 Hz Digit trajectories on their original MuJoCo terrain at 50 fps."""

import argparse
from collections.abc import Iterator
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.motion import BLUE, INK, MUTED, NAMES, ORANGE, motion_clips, push_ticks
from scripts.verify import load_study, qualification, qualification_counts, traversal_counts
from src.paths import CONFIGS, ROOT
from src.simulation.graded import graded_config
from src.simulation.terrain import Terrain

TASKS = (
    ("flat1", "Flat ground", 1, 18., 200),
    ("flat3", "Flat ground", 3, 18., 200),
    ("push100", "100 N lateral push   ·   0.10 s", 2, -1.5, 200),
    ("wave", "Waves   ·   2 cm amplitude", 1, 6.4, 250),
    ("blocks", "Staggered blocks   ·   2–4 cm", 1, 6.4, 250),
    ("slope", "Ramp   ·   5°", 1, 6.4, 250),
    ("stairs", "Stairs   ·   four 4 cm steps", 1, 6.4, 250),
    ("field", "Uneven ground   ·   6 cm relief", 1, 6.4, 250),
    ("mixed", "Rough ground → ramp → stairs", 1, 6.4, 800),
    ("rough", "Uneven ground   ·   optimized", 1, 6.4, 400),
)


@lru_cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a local sans-serif font at the requested pixel size."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size)


class Camera:
    """Render a row of four controllers with the same terrain, color and camera scale."""

    def __init__(self, terrain: Terrain, orange: bool, key: str) -> None:
        """Build a display model without changing any recorded state."""
        self.terrain = terrain
        self.stairs = next((a for kind, a, _ in terrain.sections if kind == "stairs-up"), None)
        if self.stairs is not None:
            parts = terrain.config.get("parts", [terrain.config])
            self.rise = next(p["rise"] for p in parts if p["kind"] == "stairs")
        m = terrain.load_model(ROOT / "models/digit/digit-v3-armfixed-visiblecollision.xml")
        self.model, self.data = m, mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = 480, 420
        m.vis.global_.fovy = 26
        m.vis.quality.offsamples = 4
        m.vis.quality.shadowsize = 2048
        m.vis.map.shadowclip = 2.5 / m.stat.extent
        m.tex_rgb[:] = 255
        m.geom_matid[:] = -1
        m.vis.headlight.ambient[:] = (.38, .4, .43)
        m.vis.headlight.diffuse[:] = .25
        m.vis.headlight.specular[:] = .15
        paint = (.99, .39, .055) if orange else (.035, .42, .74)
        detail = ("rod", "toe", "spring", "hip-yaw", "shoulder-yaw", "hip-roll")
        for i, body in enumerate(m.geom_bodyid):
            color = (.75, .74, .71) if m.geom_group[i] != 5 else (.63, .62, .59)
            if body:
                m.geom_group[i] = 4 if m.geom_contype[i] else 0
                dark = any(part in m.body(body).name for part in detail)
                color = (.12, .18, .23) if dark else paint
                if body == 1 and m.geom_dataid[i] != 0:
                    color = (.58, .68, .74)
            m.geom_rgba[i] = (*color, 1)
        self.camera = mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.camera.distance = 5.1 if key in ("slope", "stairs", "mixed") else 4.8
        self.camera.azimuth = 151 if key == "push100" else 109
        self.camera.elevation = -14 if key in ("blocks", "field", "rough") else -9
        self.options = mj.MjvOption()
        mj.mjv_defaultOption(self.options)
        self.options.geomgroup[4:6] = [0, 1]
        self.renderer = mj.Renderer(m, 420, 480)
        flags = self.renderer.scene.flags
        flags[mj.mjtRndFlag.mjRND_SKYBOX] = 1
        flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        flags[mj.mjtRndFlag.mjRND_FOG] = 0
        flags[mj.mjtRndFlag.mjRND_HAZE] = 0

    def render(self, pose: np.ndarray, x: float, pulse: bool) -> Image.Image:
        """Set the recorded joint positions without integrating dynamics."""
        self.data.qpos[:] = pose
        mj.mj_fwdPosition(self.model, self.data)
        self.camera.lookat[:] = (x + .05, 0, .79)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        scene = self.renderer.scene
        for geom in scene.geoms[:scene.ngeom]:
            if geom.objtype == mj.mjtObj.mjOBJ_GEOM and not self.model.geom_bodyid[geom.objid]:
                if geom.type == mj.mjtGeom.mjGEOM_PLANE:
                    geom.type = mj.mjtGeom.mjGEOM_BOX
                    geom.size[:] = [80, 1, .075]
                    geom.pos[:] = [0, 0, -.075]
                elif self.model.geom(geom.objid).name in ("ground", "exit_floor"):
                    geom.size[1:] = [1, .075]
                    geom.pos[2] = -.075
                elif self.stairs is not None and geom.pos[0] >= self.stairs:
                    # Stack the nested stair boxes without overlapping side faces.
                    top = geom.pos[2] + geom.size[2]
                    geom.size[2] = self.rise / 2
                    geom.pos[2] = top - geom.size[2]
        if self.terrain.flat:
            for k in range(int(x) - 3, int(x) + 4):
                marker(scene, (k, -.98, 0), (k, -.76, 0))
        if pulse:
            base = self.data.body("base").xipos
            marker(scene, base - (0, .89, 0), base - (0, .15, 0), arrow=True)
        for side in (-1, 1):
            light = scene.lights[scene.nlight]
            scene.nlight += 1
            light.pos[:] = (x - side, side, 3)
            light.dir[:] = (side * .5, -side * .5, -1)
            light.directional = 1
            light.castshadow = side < 0
            light.ambient[:] = 0
            light.diffuse[:] = .46
            light.specular[:] = .15
            light.attenuation[:] = (1, 0, 0)
        return Image.fromarray(self.renderer.render())


def marker(scene, start, end, arrow: bool = False) -> None:
    """Draw metre ticks or the direction of the applied lateral force."""
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    kind = mj.mjtGeom.mjGEOM_ARROW if arrow else mj.mjtGeom.mjGEOM_CAPSULE
    color = (.26, .16, .31, 1.) if arrow else (.34, .34, .34, 1.)
    mj.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                    np.array(color, dtype=np.float32))
    mj.mjv_connector(geom, kind, .04 if arrow else .012, np.array(start), np.array(end))


def course(key: str, entry: float) -> Terrain:
    """Restore the lane used by each recorded task."""
    if key in ("flat1", "flat3", "push100"):
        return Terrain()
    profiles = json.loads((CONFIGS / "terrain/adaptation.json").read_text())
    if key == "rough":
        return Terrain(graded_config(profiles, "field", 2, 3300002305, entry))
    return Terrain(graded_config(profiles, key, 2, 301, 7.1))


def scene(task: tuple, clips: dict, onset: dict, plan: dict, cases: dict,
          score: tuple) -> Iterator[Image.Image]:
    """Yield frames at trial time or relative to the onset of a phase-triggered push."""
    key, title, speed, start, length = task
    terrain = course(key, plan["entry_m"])
    cameras = [Camera(terrain, orange, key) for orange in (False, True)]
    runs = []
    for name in NAMES:
        offset = onset[name.lower()] + round(start * 50) if key == "push100" else 0
        poses = clips[name][key][offset:]
        padded = np.pad(poses[:, 0], 10, mode="reflect", reflect_type="odd")
        track = np.convolve(padded, np.hanning(21) / 10, "valid")
        violation, reason = None, None
        if key == "rough":
            case = cases["optimized", name.lower(), 3300002305, 3400002301]
            reason = case["first_violation"]
            if reason:
                # Compare integer physics steps to avoid delaying a label by one frame.
                violation = round((float(case["first_violation_s"]) - start) * 2000)
        runs.append((poses, track, violation, reason))
    for tick in range(length):
        page = Image.new("RGB", (1920, 1080), "white")
        draw = ImageDraw.Draw(page)
        draw.text((36, 53), title, INK, font(39, True), anchor="lm")
        draw.text((850, 53), "Control", BLUE, font(33, True), anchor="lm")
        draw.text((1030, 53), "Control + RL", ORANGE, font(33, True), anchor="lm")
        time_s = start + tick / 50
        stamp = f"Push {time_s:+.2f} s" if key == "push100" else f"{time_s:05.2f} s"
        draw.text((1878, 32), f"{speed} m/s    ·    1×    ·    {stamp}", INK, font(32),
                  anchor="rm")
        draw.text((1878, 74), f"Task suite    {score[0]} / {score[1]} passed", MUTED, font(28),
                  anchor="rm")
        for i, (poses, track, violation, reason) in enumerate(runs):
            row, col = divmod(i, 4)
            x, y = col * 480, 100 + row * 490
            color = ORANGE if row else BLUE
            name = NAMES[i]
            draw.rectangle((x, y, x + 479, y + 69), "#FFF4EC" if row else "#EDF5FA")
            draw.text((x + 240, y + 35), name, color, font(38, True), anchor="mm")
            flagged = violation is not None and tick * 40 >= violation
            stopped = flagged and reason == "motor_speed_limit"
            j = len(poses) - 1 if stopped else tick
            pulse = key == "push100" and 75 <= tick < 80
            page.paste(cameras[row].render(poses[j], track[j], pulse), (x, y + 70))
            if flagged:
                label = "Toe speed · stopped" if stopped else "Heading limit"
                draw.rectangle((x, y + 70, x + 479, y + 119), INK)
                draw.text((x + 240, y + 95), label, "white",
                          font(31, True), anchor="mm")
        for x in (480, 960, 1440):
            draw.line((x, 100, x, 1080), "#D6DDE2", 2)
        yield page


def preview(folder: Path) -> None:
    """Show five two-second excerpts at 25 fps with no time scaling."""
    cuts = "+".join(f"between(n,{i},{i + 99})" for i in (45, 248, 430, 947, 1470))
    filters = (
        f"select='{cuts}',setpts=N/(50*TB),framestep=2,"
        "scale=800:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5"
    )
    subprocess.run([
        "ffmpeg", "-v", "error", "-n", "-i", str(folder / "overview.mp4"),
        "-filter_complex", filters, "-r", "25", str(folder / "overview.gif"),
    ], check=True)


def main() -> None:
    """Encode recorded poses at 50 fps without interpolating motion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True)
    command = [
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "1920x1080", "-r", "50", "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(folder / "overview.mp4"),
    ]
    plan, cases = load_study()
    records = qualification(plan)
    onset = push_ticks(records[1])
    counts = qualification_counts(*records)
    methods = [m for m in plan["methods"] if not m.startswith("zero-")]
    counts["rough"] = traversal_counts(cases, "optimized", methods)
    suites = {"flat1": "Fixed speeds", "flat3": "Fixed speeds",
              "push100": "Lateral pulses", "rough": "rough"}
    clips = motion_clips()
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for task in TASKS:
            score = counts[suites.get(task[0], "Intermediate courses")]
            for page in scene(task, clips, onset, plan, cases, score):
                encoder.stdin.write(page.tobytes())
    if encoder.returncode:
        raise SystemExit(encoder.returncode)
    preview(folder)


if __name__ == "__main__":
    main()
