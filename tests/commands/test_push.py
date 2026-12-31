"""Phase-timed pushes start on the gait clock, deliver their impulse and leave the task intact."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.commands.push import CARDINAL, DIRECTIONS, recovery_status, summarize
from src.learning.env import LocomotionEnv
from src.learning.perturbations import PhasedPush, PushedSteps, gait_phase


def walking_env(max_steps):
    return LocomotionEnv(task_mode="velocity", reward_version="filtered-v2",
                         desired_velocity=(0.3, 0.0), max_steps=max_steps, seed=17)


def test_zero_force_push_preserves_the_trajectory():
    plain, pushed_env = walking_env(8), walking_env(8)
    pushed_env.physics.audit_contacts = True
    expected, actual = plain.reset(), pushed_env.reset()
    pushed = PushedSteps(pushed_env, PhasedPush(0., pushed_env.stance, 0., 3, (0, 0, 0)))
    np.testing.assert_array_equal(actual, expected)
    for _ in range(8):
        expected = plain.step(np.zeros(4))
        actual = pushed.step(np.zeros(4))
        np.testing.assert_array_equal(actual[0], expected[0])
        assert actual[1:] == expected[1:]
    assert pushed_env.contact_report()["powered_ticks"] == 8 * pushed_env.action_repeat
    np.testing.assert_array_equal(pushed_env.physics.d.qpos, plain.physics.d.qpos)
    np.testing.assert_array_equal(pushed_env.physics.d.qvel, plain.physics.d.qvel)


def test_push_starts_at_the_requested_support_and_phase_and_restores_the_wrench():
    env = walking_env(60)
    env.reset()
    first = env.stance
    push = PhasedPush(after_s=0., stance=-first, phase=0.3, duration_steps=2,
                      force_world_n=(0, 40, 0))
    pushed = PushedSteps(env, push)
    forces = []
    original = env.physics.step

    def recording_step(torque, names):
        forces.append(env.physics.d.xfrc_applied[pushed.body, 1])
        return original(torque, names)

    env.physics.step = recording_step
    while pushed.end_s is None:
        before = (env.stance, gait_phase(env), len(forces))
        pushed.step(np.zeros(4))
        if pushed.start_s is not None and pushed.remaining == 1:
            started = before
    assert started[0] == -first and 0.3 <= started[1] < 0.3 + env.control_dt / 0.2
    assert pushed.start_phase == started[1]
    assert forces[:started[2]] == [0] * started[2]
    assert forces[started[2]:] == [40] * (2 * env.action_repeat)
    np.testing.assert_allclose(pushed.impulse_world_ns, [0, 40 * 2 * env.control_dt, 0])
    assert pushed.end_s == pytest.approx(pushed.start_s + 2 * env.control_dt)
    assert not env.physics.d.xfrc_applied.any()
    pushed.step(np.zeros(4))
    assert forces[-1] == 0


@pytest.mark.parametrize("kwargs", [
    dict(stance=0), dict(phase=1.0), dict(duration_steps=0),
    dict(force_world_n=(0, np.inf, 0)), dict(after_s=np.nan),
])
def test_invalid_phased_pushes_are_rejected(kwargs):
    valid = dict(after_s=1., stance=1, phase=0.5, duration_steps=2, force_world_n=(1, 0, 0))
    with pytest.raises(ValueError):
        PhasedPush(**{**valid, **kwargs})


def test_summary_reports_the_largest_force_recovered_on_every_seed_with_all_below_it():
    def row(seed, force, recovered, reason=None):
        return dict(seed=seed, direction="left", phase=0.2, force_n=force, recovered=recovered,
                    termination_reason=reason)

    rows = [row(1, 100., True), row(2, 100., True), row(1, 200., True), row(2, 200., False),
            row(1, 300., True), row(2, 300., False, "fall")]
    [cell] = summarize(rows, [300., 100., 200.], mass_kg=50., pulse_seconds=0.1)
    assert cell["largest_recovered_force_n"] == 100.
    assert cell["largest_recovered_impulse_ns"] == pytest.approx(10.)
    assert cell["largest_recovered_velocity_change_m_s"] == pytest.approx(0.2)
    assert (cell["recovered_cases"], cell["cases"]) == (4, 6)
    assert cell["failure_reasons"] == ["fall", "not_settled"]


def test_summary_explains_unstable_recovery_after_velocity_settles():
    """A heading miss can coexist with full speed recovery at the tested force."""
    row = dict(seed=1, direction="right", phase=.2, force_n=100., recovered=True,
               stable_recovery=False, termination_reason=None, status="recovered",
               peak_heading_rad=.208114, peak_absolute_lateral_m=.2, peak_tilt_rad=np.deg2rad(10))
    [cell] = summarize([row], [100.], 50., .1)
    assert cell["largest_recovered_force_n"] == 100.
    assert (cell["recovered_cases"], cell["stable_cases"]) == (1, 0)
    assert cell["failure_reasons"] == ["heading"]


def test_recovery_requires_delivery_observation_and_continuous_dwell():
    pushed = SimpleNamespace(
        env=SimpleNamespace(control_dt=.02), start_s=1., end_s=1.1,
        push=PhasedPush(1., 1, .2, 5, (100, 0, 0)), impulse_world_ns=[10., 0., 0.],
    )
    info = dict(simulation_time=9.1, terminated=False)
    assert recovery_status(pushed, info, 8., 7.1) == "recovered"
    assert recovery_status(pushed, info, 8., 7.12) == "not_settled"
    assert recovery_status(pushed, info, 8., None) == "not_settled"
    assert recovery_status(pushed, info, 8.02, 2.) == "short_observation"
    pushed.impulse_world_ns = [0., 10., 0.]
    assert recovery_status(pushed, info, 8., 2.) == "incomplete_pulse"
    pushed.end_s = 1.08
    pushed.impulse_world_ns = [10., 0., 0.]
    assert recovery_status(pushed, info, 8., 2.) == "incomplete_pulse"
    assert recovery_status(pushed, dict(info, terminated=True), 8., 2.) == "terminated"
    pushed.start_s = pushed.end_s = None
    assert recovery_status(pushed, info, 8., 2.) == "not_triggered"
    assert recovery_status(pushed, dict(info, terminated=True), 8., None) == "before_onset"


def test_summary_does_not_credit_an_incomplete_seed_group():
    rows = [dict(seed=s, direction="left", phase=.2, force_n=f, recovered=True,
                 termination_reason=None) for s, f in [(1, 0), (2, 0), (1, 100)]]
    assert summarize(rows, [0, 100], 50., .1)[0]["largest_recovered_force_n"] == 0.


def test_signed_diagonal_impulse_and_incomplete_windows():
    """Signed vector scoring retains the actual command and rejects truncated evidence."""
    from src.commands.push import RecoveryWindow

    env = walking_env(60)
    env.reset()
    event = dict(stance=-env.stance, phase=.35, steps=4, speed=.3,
                 force=[-50 / np.sqrt(2), 50 / np.sqrt(2), 0.])
    env.hold_start = (-4., 0.)
    window = RecoveryWindow(env, event)
    horizon = dict(terminated=False, truncated=True)
    result = window.score(horizon)
    assert result["status"] == "not_triggered" and result["delivery"] == "before_onset"
    assert result["recovery_failures"] == ["not_triggered"] and not result["full_window"]
    assert not result["recovered"] and not result["stable_recovery"]
    while window.pulse is None or window.pulse.end_s is None:
        window.step(np.zeros(4))
    result = window.score(dict(terminated=True))
    assert result["impulse_ns"] == pytest.approx(.08 * np.array(event["force"]))
    assert result["onset"]["stance"] == event["stance"]
    assert result["onset"]["phase"] >= .35
    assert result["delivery"] == "full" and result["duration_s"] == pytest.approx(.08)
    assert not result["stable_recovery"] and result["heading_margin_rad"] is None
    assert result["status"] == "terminated"
    with pytest.raises(ValueError, match="Unfinished flat push evaluation"):
        window.score(dict(terminated=False))
    result = window.score(horizon)
    assert result["status"] == result["recovery_failures"][0] == "short_observation"
    assert result["delivery"] == "full" and not result["full_window"]
    assert not result["recovered"] and not result["stable_recovery"]
    assert window.score(dict(horizon, terminated=True))["status"] == "terminated"
    window.traversal = SimpleNamespace(contacts={})
    result = window.score(dict(terminated=False))
    assert result["status"] == result["recovery_failures"][0] == "short_observation"
    assert result["delivery"] == "full" and result["duration_s"] == pytest.approx(.08)
    assert not result["full_window"] and result["heading_margin_rad"] is None
    assert not result["recovered"] and not result["stable_recovery"]


def test_combined_force_never_fires_after_expired_surface_crossing():
    """Loading another surface during the crossing preserves the failed trigger."""
    from src.commands.push import RecoveryWindow

    env = walking_env(65)
    env.reset()
    event = dict(stance=-env.stance, phase=.35, steps=4, speed=.3,
                 force=[0., -75., 0.], surface="slope-up")
    course = SimpleNamespace(contacts={0: {"t": 0., "zone": "slope-up"}}, support={})
    window = RecoveryWindow(env, event, course)
    for _ in range(52):
        window.step(np.zeros(4))
    course.support.update({i: {"zone": "slope-up", "t": 1.04} for i in (0, 1)})
    window.step(np.zeros(4))
    result = window.score(env.last_info)
    assert result["crossing_timeout"] and result["delivery"] == "before_onset"
    assert result["impulse_ns"] is None and not result["stable_recovery"]
    assert result["status"] == "not_triggered"
    assert result["recovery_failures"] == ["not_triggered"] and not result["full_window"]
    result = window.score(dict(terminated=True))
    assert result["status"] == result["delivery"] == "before_onset"
    assert result["recovery_failures"] == ["before_onset"]


def test_terminated_pulse_records_partial_delivery():
    """An interrupted signed force cannot receive a full recovery window."""
    from src.commands.push import RecoveryWindow

    env = walking_env(12)
    env.reset()
    env.hold_start = (-4., 0.)
    event = dict(stance=env.stance, phase=.01, steps=15, speed=.3, force=[0., -75., 0.])
    window = RecoveryWindow(env, event)
    for _ in range(12):
        window.step(np.zeros(4))
    result = window.score(dict(terminated=True))
    assert result["delivery"] == "partial"
    assert result["impulse_ns"][1] == pytest.approx(-75 * result["duration_s"])
    assert result["heading_margin_rad"] is None and not result["full_window"]
    horizon = dict(terminated=False, truncated=True)
    flat = window.score(horizon)
    window.traversal = SimpleNamespace(contacts={})
    for result in (flat, window.score(horizon)):
        assert result["status"] == result["recovery_failures"][0] == "incomplete_pulse"
        assert result["delivery"] == "partial" and not result["full_window"]
        assert not result["recovered"] and not result["stable_recovery"]
    with pytest.raises(ValueError, match="Incomplete pulse without physical termination"):
        window.score(dict(terminated=False))


def test_loaded_seam_keeps_course_contact_and_excludes_outside_foot():
    """A support sole straddling the entry qualifies even with a simultaneous apron load."""
    import mujoco

    from src.commands.traversal import Traversal

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="ground" type="box" pos="-.5 0 -.01" size=".5 1 .01"/>
          <geom name="lane" type="box" pos=".65 0 -.01" size=".65 1 .01" group="5"/>
          <body name="left-foot" pos=".02 0 .049">
            <freejoint/><geom type="box" size=".11 .06 .05" group="1"/>
            <body name="left-toe-roll"/>
          </body>
          <body name="right-foot" pos="-.02 .8 .049">
            <freejoint/><geom type="box" size=".11 .06 .05" group="1"/>
            <body name="right-toe-roll"/>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    world = SimpleNamespace(flat=False, relief=None, height=lambda points: np.zeros(len(points)))
    physics = SimpleNamespace(m=model, d=data, terrain=world,
                              step=lambda torque, names: mujoco.mj_step(model, data))
    observer = Traversal(physics, [("field", 0., 1.)], 1., track_support=True)
    physics.step(None, None)
    assert observer.support[0]["zone"] == "field"
    assert observer.support[1]["zone"] == "flat"
    assert set(observer.contacts) == {("field", 0)}
    assert observer.contacts["field", 0]["force"] > 1.
    assert observer.support[0]["t"] == data.time
    assert not observer.score(np.zeros(3), None)["contact_ok"]


def _clock_window(force: float = 75., course: SimpleNamespace | None = None) -> tuple:
    """Hold an event one decision before 5 s on a fake clock without any dynamics."""
    import mujoco

    from src.commands.push import RecoveryWindow

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="base"><freejoint/><geom size=".1"/></body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    env = SimpleNamespace(
        physics=SimpleNamespace(m=model, d=data), reference="fourier", stance=-1,
        stance_start_time=4.87, gait=SimpleNamespace(duration=.4), control_dt=.02,
        hold_start=(1., 0.), initial_xyz=np.zeros(3), velocity=(.3, 0.),
        decision_peak_yaw=0., decision_peak_lateral=0., decision_peak_tilt=0.,
    )

    def step(action):
        """Advance the injected control clock by one decision."""
        data.time += env.control_dt
        env.last_info = dict(simulation_time=data.time, elapsed_step_seconds=env.control_dt,
                             filtered_velocity=env.velocity, terminated=False)
        return None, 0., False

    env.step = step
    data.time = 4.98
    window = RecoveryWindow(env, dict(
        stance=-1, phase=.3, steps=4, speed=.3, force=[0., force, 0.], surface="field",
    ), course)
    window.step(None)
    data.time = 5.
    return env, window


@pytest.mark.parametrize("offset, fires", [(0., True), (-5e-10, True), (-1e-8, False)])
def test_flat_event_fires_on_a_crossing_at_the_arming_decision(offset, fires) -> None:
    """Arming shares the 1e-9 s push tolerance and keeps the previous decision's phase."""
    env, window = _clock_window()
    assert window.pulse is None
    env.physics.d.time = 5. + offset
    window.step(None)
    assert (window.onset is not None) is fires
    if fires:
        assert window.onset["time_s"] == window.pulse.start_s == 5. + offset
        assert window.pulse.impulse_world_ns[1] == pytest.approx(75. * .02)


@pytest.mark.parametrize("age, fires", [(0., True), (.0005, False), (.08, False)])
def test_surface_event_requires_a_load_on_the_tick_before_onset(age, fires) -> None:
    """A support record even one physics tick old cannot start the force."""
    course = SimpleNamespace(contacts={("field", 0): {"zone": "field", "t": 4.9}}, support={})
    env, window = _clock_window(course=course)
    course.support = {0: {"zone": "field", "t": 5. - age}}
    window.step(None)
    assert (window.onset is not None) is fires
    # Unloading cannot interrupt a started pulse, and a fresh load cannot fire late.
    course.support = {} if fires else {0: {"zone": "field", "t": env.physics.d.time}}
    for _ in range(3):
        window.step(None)
    assert (window.pulse.end_s is not None) is fires
    assert window.pulse.impulse_world_ns[1] == pytest.approx(75. * .08 if fires else 0.)


@pytest.mark.parametrize("peaks, speed", [
    *[(np.where(np.arange(3) == i, x, 0.), 1.) for i in range(3) for x in (np.nan, np.inf, -1.)],
    (np.array([]), 1.), (np.zeros(2), 1.), (np.zeros(4), 1.), (np.zeros(3), np.nan),
])
def test_traversal_score_rejects_invalid_measurements(peaks, speed) -> None:
    """Invalid measurements cannot be counted as successful or as real posture violations."""
    from src.commands.traversal import Traversal

    course = SimpleNamespace(
        zones=[("field", 0., 1.)], contacts={("field", 0): {}, ("field", 1): {}}, start=0.,
        end=1., error=0., speed=1., exit_s=4., first_crossing_s=4.,
    )
    assert Traversal.score(course, np.array([.2, .2, .17]), None)["traversal"]
    course.speed = speed
    with pytest.raises(ValueError, match="Traversal"):
        Traversal.score(course, peaks, None)


def test_nonfinite_velocity_cannot_start_recovery() -> None:
    """An invalid velocity is missing evidence, even during a full zero event."""
    env, window = _clock_window(force=0.)
    env.velocity = (np.nan, 0.)
    with pytest.raises(ValueError, match="Nonfinite recovery velocity"):
        window.step(None)


@pytest.mark.parametrize("terrain", [False, True])
@pytest.mark.parametrize("force, settle_s, heading, status, failures", [
    (75., 1., .1, "recovered", []),
    (75., 7., .1, "not_settled", ["not_settled"]),
    (0., 0., 0., "recovered", []),
    (75., 1., .25, "recovered", ["heading"]),
])
def test_synthetic_eight_second_window(
    terrain, force, settle_s, heading, status, failures,
) -> None:
    """Score injected velocity, posture and support over a complete fake-clock window."""
    contacts = {("field", 0): {"zone": "field", "t": 4.9}}
    course = SimpleNamespace(contacts=contacts, support={}) if terrain else None
    env, window = _clock_window(force, course)
    env.decision_peak_yaw = heading
    for _ in range(404):
        assert not window.observed
        t = env.physics.d.time
        # The half-step offset avoids rounding at release (5.08 s).
        env.velocity = (.6 if t < 5.07 + settle_s else .3, 0.)
        if terrain:
            course.support = {0: {"zone": "field" if t < 11.05 else "flat", "t": t},
                              1: {"zone": "field", "t": 5.}}
        window.step(None)
    result = window.score(env.last_info)
    assert window.observed and result["full_window"] and result["delivery"] == "full"
    assert result["status"] == status and result["recovery_failures"] == failures
    assert result["recovered"] is (status == "recovered")
    assert result["stable_recovery"] is (not failures)
    assert result["impulse_ns"] == pytest.approx([0., .08 * force, 0.])
    assert result["heading_margin_rad"] == pytest.approx(.2 - heading)
    assert result["final_surfaces"] == (["flat"] if terrain else [])
    assert not env.physics.d.xfrc_applied.any()
    if result["recovered"]:
        assert result["recovery_s"] == pytest.approx(settle_s + .02)


def test_diagonal_pushes_preserve_force_magnitude_and_cardinal_defaults():
    """A 100 N diagonal is 100 N in total, with two signed equal components."""
    assert CARDINAL == ("forward", "backward", "left", "right")
    assert len(DIRECTIONS) == 8
    for x, sx in (("forward", 1), ("backward", -1)):
        for y, sy in (("left", 1), ("right", -1)):
            force = 100 * np.asarray(DIRECTIONS[f"{x}-{y}"])
            np.testing.assert_allclose(force, np.array([sx, sy, 0]) * np.sqrt(5000))


def test_opposite_pair_requires_both_impulses_and_observation_after_second():
    """Cancelling impulses cannot mask a partial delivery or premature stop."""
    env = SimpleNamespace(control_dt=.02)
    first = SimpleNamespace(env=env, start_s=1., end_s=1.1, impulse_world_ns=[0, 10, 0],
                            push=PhasedPush(1., -1, .2, 5, (0, 100, 0)))
    second = SimpleNamespace(env=env, start_s=1.3, end_s=1.4, impulse_world_ns=[0, -10, 0],
                             push=PhasedPush(1., 1, .2, 5, (0, -100, 0)))
    info = dict(simulation_time=9.1, terminated=False)
    assert recovery_status(first, info, 8., 7., second) == "short_observation"
    info["simulation_time"] = 9.4
    assert recovery_status(first, info, 8., 7., second) == "recovered"
    first.impulse_world_ns = [0, 9, 0]
    second.impulse_world_ns = [0, -9, 0]
    assert recovery_status(first, info, 8., 7., second) == "incomplete_pulse"
    first.impulse_world_ns = [0, 10, 0]
    second.start_s = None
    assert recovery_status(first, info, 8., 7., second) == "not_triggered"
    info["terminated"] = True
    assert recovery_status(first, info, 8., None, second) == "terminated"


def test_phase_two_grids_cover_pairs_and_matched_controls():
    """Keep both grids disjoint and every pushed case paired with its zero control."""
    from pathlib import Path
    from runpy import run_path

    module = run_path(str(Path(__file__).resolve().parents[2]
                          / "scripts/push-adaptation/cases.py"))
    development = [key for unit in module["development"]() for key in unit["keys"]]
    regression = [key for unit in module["plan"]() for key in unit["keys"]]
    assert set(development).isdisjoint(regression)
    for keys, count, controls in ((development, 24, 8), (regression, 82, 26)):
        assert len(keys) == len(set(keys)) == count
        assert sum("|f0|" in key for key in keys) == controls
        assert all(module["control_key"](key) in keys for key in keys)
    for direction in ("same", "opposite"):
        pairs = [k for k in regression if k.endswith("|" + direction) and "|f100|" in k]
        assert {k.split("|")[3] for k in pairs} == {"left", "right"}


def test_push_retry_preserves_valid_siblings_and_only_repeats_bad_keys(tmp_path, monkeypatch):
    """Keep a valid pass and physical failure when another key is invalid or interrupted."""
    import json
    from pathlib import Path
    from runpy import run_path
    import sys

    scripts = Path(__file__).resolve().parents[2] / "scripts/push-adaptation"
    cases = SimpleNamespace(**run_path(str(scripts / "cases.py")))
    monkeypatch.setitem(sys.modules, "cases", cases)
    dispatch = SimpleNamespace(**run_path(str(scripts / "dispatch.py")))
    spec = cases.development()[0]
    plan = (tmp_path, {"ppo": {}}, [spec])

    def save(unit, index, rows, status):
        """Write a completed attempt with its ledger entry."""
        path = tmp_path / "ppo" / unit["name"] / f"attempt-{index}"
        path.mkdir(parents=True)
        (path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        dispatch.append(tmp_path, dict(row="ppo", unit=unit["name"], attempt=index,
                                       status=status, rows=len(rows)))

    passed = dict(direction="left", phase=.2, force_n=100., status="recovered",
                  invalid=False, stable_recovery=True)
    failed = dict(passed, phase=.7, status="before_onset", stable_recovery=False)
    invalid = dict(passed, direction="right", status="not_triggered", invalid=True,
                   stable_recovery=False)
    save(spec, 1, [invalid, failed, passed], "timeout")
    jobs = dispatch.pending(*plan)
    assert [job[1]["keys"] for job in jobs] == [[key] for key in spec["keys"][2:]]
    save(jobs[0][1], 2, [dict(passed, direction="right")], "complete")
    save(jobs[1][1], 2, [dict(invalid, phase=.7)], "invalid")
    assert not dispatch.pending(*plan)
    assert dispatch.collect(*plan) == dict(recovered=2, before_onset=1,
                                          unresolved_not_triggered=1)
    results = list(map(json.loads, (tmp_path / "cases.jsonl").read_text().splitlines()))
    assert [r["key"] for r in results] == spec["keys"]
    assert [r["attempts"] for r in results] == [1, 1, 2, 2]
    assert [r["stable"] for r in results] == [True, False, True, False]


def test_abrupt_worker_exit_preserves_completed_cases():
    """A dead worker must release the parent even after a pipe-sized result."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
import multiprocessing
import os
from src.commands.push import _fork_cases

def run(case):
    if case == 'crash':
        os._exit(17)
    return bytes(200000)

rows = _fork_cases(run, ['ok', 'crash'], 1)
assert len(next(rows)) == 200000
try:
    next(rows)
except RuntimeError as exc:
    assert 'crash' in str(exc) and '17' in str(exc)
else:
    raise AssertionError('Lost worker exit')
assert not multiprocessing.active_children()
"""], check=True, timeout=30)


def test_startup_stop_records_every_planned_push(tmp_path, monkeypatch):
    """A physical stop before arming leaves one failed row per planned case."""
    import json
    from src.commands.push import main

    monkeypatch.setattr(LocomotionEnv, "_reason", lambda self: "fall")
    out = tmp_path / "early"
    assert main(["--method", "alip-mpc", "--forces", "0", "100", "--output", str(out)]) == 0
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [row["force_n"] for row in rows] == [0, 100]
    for row in rows:
        assert row["status"] == "before_onset" and row["termination_reason"] == "fall"
        assert row["push_start_s"] is None and row["peak_heading_rad"] is None
        assert not row["invalid"] and not row["recovered"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cases"] == 2 and summary["stable_cases"] == 0
