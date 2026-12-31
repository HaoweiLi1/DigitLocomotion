"""Score loaded course contacts and a continuous exit hold."""

import json
import math

import mujoco
import numpy as np

from src.paths import CONFIGS, DATA
from src.simulation.contacts import ExitPlane, FootContactLoads, record_loads


SURFACES = DATA / "uneven-ground.json"
PROFILES = CONFIGS / "terrain/adaptation.json"


def surface_task(surface: str, seed: int | None = None) -> dict:
    """Use the field study's geometry, start and 35-second forward command."""
    from src.simulation.graded import graded_config

    plan = json.loads(SURFACES.read_text())
    if surface not in plan["surfaces"]:
        raise ValueError("Choose a surface from " + ", ".join(plan["surfaces"]))
    if seed is None:
        seed = plan["resets"][0]
    if seed not in plan["resets"]:
        raise ValueError(f"Choose a recorded start from {plan['resets']}")
    geometry = graded_config(json.loads(PROFILES.read_text()), "field", 2,
                             plan["surfaces"][surface], plan["entry_m"])
    return dict(desired_velocity=[1., 0.], seed=seed, max_steps=1750,
                initial_velocity_noise=.02, action_repeat=40, terrain_config=geometry)


def surface_error(physics, zones: list) -> float:
    """Return the largest gap in metres between terrain heights and collision rays."""
    world = physics.terrain
    model, data = physics.m, physics.d
    tracks = [-.313, .013, .317]
    # Small offsets keep rays off collision edges and sample both sides of each transition.
    xs = np.linspace(zones[0][1] - .11, zones[-1][2] + .13, 97) + .00031
    xs = [*xs, *(x + dx for _, a, b in zones for x in (a, b) for dx in (-.001, .001))]
    points = [(x, y) for x in xs for y in tracks]
    if world.relief:
        field = world.relief
        for index in (field.heights.argmin(), field.heights.argmax()):
            # Height rows run along world y and columns along world x.
            j, i = np.unravel_index(index, field.heights.shape)
            y = np.clip(j * field.grid - field.width / 2, -.999, .999)
            points.append((field.start + i * field.grid + .0001, y + .00003))
    distances = []
    group = np.zeros(6, np.uint8)
    group[5] = group[model.geom("ground").group[0]] = 1
    geom = np.zeros(1, np.int32)
    for x, y in points:
        ray = mujoco.mj_ray(model, data, np.array([x, y, 3.]), np.array([0., 0., -1.]),
                            group, 1, -1, geom)
        if ray < 0 or model.geom_bodyid[geom[0]]:
            raise ValueError(f"Missing world surface at {x}, {y}")
        distances.append(ray)
    error = float(np.max(abs(3 - np.array(distances) - world.height(points))))
    if error > 1e-6:
        raise ValueError(f"World collision error {error} m")
    return error


class Traversal:
    """Observe loaded contacts and exit progress on each physics tick."""

    def __init__(self, physics, zones: list, width: float, *, track_support: bool = False) -> None:
        """Attach the observer to one reset simulation and its course sections."""
        self.physics = physics
        self.zones = zones
        self.width = width
        self.start, self.end = zones[0][1], zones[-1][2]
        self.error = surface_error(physics, zones)
        model = physics.m
        self.feet = FootContactLoads(model)
        self.exit_plane = ExitPlane(model, self.end)
        self.surfaces = ({model.geom("ground").id} if physics.terrain.flat else
                         set(np.flatnonzero(model.geom_group == 5)))
        self.contacts = {}
        self.support = {} if track_support else None
        self.floor = {model.geom("ground").id}
        if physics.terrain.relief:
            self.floor.add(model.geom("exit_floor").id)
        self.exit_s = self.speed = self.first_crossing_s = None
        self.integrate = physics.step
        physics.step = self.step

    def step(self, torque, names):
        """Advance one tick, then update contacts and the exit hold."""
        result = self.integrate(torque, names)
        data = self.physics.d
        x, t = float(data.qpos[0]), float(data.time)
        # Record floor first so a loaded course contact wins when a sole spans the seam.
        if self.support is not None:
            record_loads(self.physics, self.feet, self.floor, [("flat", -math.inf, math.inf)],
                         {}, latest=self.support)
        if self.start - 1 < x < self.end + 1:
            record_loads(self.physics, self.feet, self.surfaces, self.zones, self.contacts,
                         width=self.width, latest=self.support)
        # Losing exit clearance restarts the hold but keeps the first crossing time.
        if not self.exit_plane.cleared(data):
            self.exit_s = self.speed = None
        elif self.exit_s is None:
            self.exit_s, self.exit_x = t, x
            if self.first_crossing_s is None:
                self.first_crossing_s = t
        # Mean world x speed over a 3 s hold, with slack for accumulated time error.
        elif self.speed is None and t - self.exit_s >= 3. - 1e-9:
            self.speed = (x - self.exit_x) / (t - self.exit_s)
        return result

    def score(self, peaks: np.ndarray, termination: str | None) -> dict:
        """Return the traversal result, failure reasons and measurements."""
        contact_ok = ({z[0] for z in self.zones} == {z for z, side in self.contacts}
                      and {side for z, side in self.contacts} == {0, 1})
        if np.shape(peaks) != (3,) or not all(math.isfinite(p) and p >= 0 for p in peaks):
            raise ValueError("Traversal requires three finite nonnegative posture peaks")
        if self.speed is not None and not math.isfinite(self.speed):
            raise ValueError("Traversal exit speed must be finite")
        # Limits are heading in rad, lateral offset in m and tilt in rad.
        failures = [name for name, peak, limit in zip(
            ("heading", "lateral", "tilt"), peaks, (.2, .2, math.radians(10))
        ) if peak > limit]
        if termination:
            failures.insert(0, termination)
        if not contact_ok:
            failures.append("missed_contact")
        if self.speed is None:
            failures.append("no_exit_hold")
        elif abs(self.speed - 1.) > .15:
            failures.append("exit_speed")
        return dict(traversal=not failures, failures=failures, entry=self.start, end=self.end,
                    ray_max_error_m=self.error, contacts=list(self.contacts.values()),
                    contact_ok=contact_ok, first_crossing_s=self.first_crossing_s,
                    exit_time=self.exit_s, recovery_speed=self.speed)


def run_surface(env, policy, *, at: float | None = None) -> dict:
    """Score one crossing through the first exit hold, physical stop or time limit."""
    from src.learning.rollout import EpisodeMetrics

    env.physics.audit_contacts = True
    state = env.reset()
    terrain = env.physics.terrain
    monitor = Traversal(env.physics, terrain.sections, terrain.config["width"])
    metrics = EpisodeMetrics(env.desired_velocity, env.action_limit, env.max_steps)
    peaks = np.zeros(3)
    try:
        while True:
            action = np.asarray(policy(state), dtype=np.float64)
            state, reward, done = env.step(action)
            info = env.last_info
            metrics.add(action, reward, info)
            peaks = np.maximum(peaks, [env.decision_peak_yaw, env.decision_peak_lateral,
                                       env.decision_peak_tilt])
            if at is not None and info["simulation_time"] >= at - 1e-9:
                model = env.physics.m
                loads = FootContactLoads(model).read(model, env.physics.d)
                print(f"At {info['simulation_time']:.2f} s, peak heading so far "
                      f"{info['max_physics_heading_rad']:.4f} rad")
                print("Left and right loads (N)", loads, "action", action)
                at = None
            if done or monitor.speed is not None:
                break
    finally:
        env.physics.step = monitor.integrate
    if at is not None:
        print("Trial ended before the requested sample")
    course = monitor.score(peaks, info["termination_reason"] if info["terminated"] else None)
    course.update(heading_rad=float(peaks[0]), lateral_m=float(peaks[1]), tilt_rad=float(peaks[2]))
    course["contact_audit"] = env.contact_report()
    course["contact_checked_pass"] = (
        course["traversal"] and course["contact_audit"]["collision_free"]
    )
    episode = metrics.finish(info)
    if not done:
        episode.update(termination_reason="exit_dwell", truncated=True)
    episode["course"] = course
    return episode
