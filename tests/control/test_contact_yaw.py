"""Contact allocation, heading/rate units, reset and real-model low-speed parity."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.control import stance_moment
from src.control.yaw import HeadingYawControl
from src.paths import ROOT
from src.simulation.contacts import FootContactLoads
from src.simulation.mujoco import MujocoSimulation


def configuration(**overrides):
    return dict(version="contact-yaw-v1", speed_range_m_s=[2.25, 2.5],
                allocation="contact", policy_weight=0., heading_gain_per_s=2., rate_gain_s=.08,
                rate_limit_rad_s=1., rate_filter_s=0., contact_filter_s=0.,
                contact_threshold_n=20., swing_scale=0., flight_scale=0., **overrides)


def test_heading_rate_sign_allocation_flight_and_bounds():
    control = HeadingYawControl(configuration(), 2.5)
    # Positive heading -> negative target yaw rate -> negative support hip correction.
    np.testing.assert_allclose(control.update(.1, 0., np.array([500., 0.]), -1, 0., .0005),
                               [-.016, 0.])
    assert control.last["target_yaw_rate_rad_s"] == pytest.approx(-.2)
    np.testing.assert_allclose(control.update(.1, 0., np.array([0., 500.]), -1, 0., .0005),
                               [0., -.016])  # actual support overrides the stale planned leg
    np.testing.assert_allclose(control.update(.1, 0., np.array([250., 250.]), 1, 0., .0005),
                               [-.008, -.008])
    np.testing.assert_array_equal(control.update(.1, 0., np.zeros(2), 1, 0., .0005), [0., 0.])
    for h, rate in [(100., 100.), (-100., -100.)]:
        output = control.update(h, rate, np.array([300., 100.]), -1, 0., .0005)
        assert abs(output).max() <= .04
        assert abs(output).sum() <= .04
    control.reset()
    assert control.rate is None and control.loads is None and control.last == {}


def test_current_stance_mapping_preserves_policy_intent_at_switch():
    config = configuration()
    config.update(allocation="scheduled", policy_weight=1., swing_scale=.25)
    control = HeadingYawControl(config, 2.5)
    # World steering intent is held across the switch; the current stance sets the signs.
    left = control.update(0., 0., np.zeros(2), -1, .03, .0005)
    right = control.update(0., 0., np.zeros(2), 1, .03, .0005)
    np.testing.assert_array_equal(left, [-.03, .0075])
    np.testing.assert_array_equal(right, [.0075, -.03])


def test_real_model_contact_loads_have_physical_shape_and_no_state_mutation():
    sim = MujocoSimulation()
    sim.initialize()
    sensor = FootContactLoads(sim.m)
    for _ in range(8):
        sim.step()
    q, dq = sim.d.qpos.copy(), sim.d.qvel.copy()
    loads = sensor.read(sim.m, sim.d)
    assert loads.shape == (2,) and np.isfinite(loads).all() and np.all(loads >= 0)
    np.testing.assert_array_equal(sim.d.qpos, q)
    np.testing.assert_array_equal(sim.d.qvel, dq)


def test_yaw_configuration_rejects_changed_or_ambiguous_versions():
    config = configuration()
    for override in ({"version": "unknown"}, {"policy_weight": 2.}, {"speed_range_m_s": [2., 2.]},
                     {"contact_threshold_n": 0.}, {"rate_filter_s": -1.}):
        with pytest.raises(ValueError):
            HeadingYawControl({**config, **override}, 2.5)


def test_v2_aligned_swing_is_versioned_and_keeps_per_hip_envelope():
    config = configuration()
    config["swing_scale"] = -.5
    with pytest.raises(ValueError):
        HeadingYawControl(config, 2.5)
    config["version"] = "contact-yaw-v2"
    control = HeadingYawControl(config, 2.5)
    np.testing.assert_allclose(control.update(.1, 0., np.array([500., 0.]), -1, 0., .0005),
                               [-.016, -.008])
    for loads in (np.array([500., 0.]), np.array([0., 500.]), np.array([250., 250.])):
        offsets = control.update(1., 10., loads, -1, 0., .0005)
        assert np.all(offsets <= 0) and abs(offsets).max() <= .04
    np.testing.assert_array_equal(control.update(.1, 0., np.zeros(2), -1, 0., .0005), [0., 0.])
    with pytest.raises(ValueError):
        HeadingYawControl({**config, "swing_scale": -1.1}, 2.5)


def test_frozen_evaluate_controller_override_records_identity_without_learning(tmp_path):
    from src.commands.train import main

    checkpoint = ROOT / "models/checkpoints/ppo.pt"
    before = checkpoint.read_bytes()
    profile = json.loads((ROOT / "configs/training/policy-schedule.json").read_text())
    controller = tmp_path / "control.json"
    controller.write_text(json.dumps(profile))
    output = tmp_path / "evaluate"
    assert main(evaluate=True, argv=[
        "--checkpoint", str(checkpoint), "--policy-control-config", str(controller),
        "--episodes", "1", "--max-steps", "2", "--desired-velocity", "2.5", "0",
        "--output", str(output),
    ]) == 0
    report = json.loads((output / "report.json").read_text())
    effective = json.loads((output / "effective_config.json").read_text())
    assert report["real_gradient_updates"] == 0 and not report["actor_parameters_changed"]
    assert effective["sources"]["controller"] == str(controller)
    assert effective["speed_schedule"] == profile["speed_schedule"]
    assert checkpoint.read_bytes() == before


ANGULAR_Z = np.array([.1, 1., .2, .05])
LINEAR_XY = np.array([[.1, .2, .5, .3], [.4, -.1, .2, .1]])
MOTORS = [side + "-" + joint for side in ("left", "right")
          for joint in ("hip-roll", "hip-yaw", "hip-pitch", "knee")]
BASE_KEYS = ["requested_moment_nm", "left_load_n", "right_load_n", "torque_limit_events"]
RESERVE_KEYS = ["reserve_nm", "reserve_peak_nm", "reserve_clips"]


def reserve_settings(allocation: object = "loaded", **overrides: object) -> dict[str, object]:
    """Return a reserve object with optional overrides."""
    settings = dict(allocation=allocation, preview_s=.1, start_rad=.1, full_rad=.2, moment_nm=40.)
    if allocation in ("lever", "blend"):
        settings["force_ratio"] = 1.
    return {**settings, **overrides}


def stance_fixture(monkeypatch: pytest.MonkeyPatch, loads: tuple[float, float],
                   **options: object) -> tuple[stance_moment.StanceYawMoment, SimpleNamespace]:
    """Return a controller and live state with fixed Jacobians, loads and kinematics."""
    live = SimpleNamespace(xpos=np.array([[1., 2.2, 0.], [1.3, 1.6, 0.]]),
                           subtree_com=np.array([[1., 2., .9]]), jacobian_feet=[])

    def fill_jacobian(model: object, data: SimpleNamespace, jacp: np.ndarray | None,
                      jacr: np.ndarray, foot: int) -> None:
        """Write the fixed Jacobian blocks of one foot."""
        data.jacobian_feet.append(foot)
        columns = slice(4 * foot, 4 * foot + 4)
        jacr[:] = 0.
        jacr[2, columns] = ANGULAR_Z
        if jacp is not None:
            jacp[:] = 0.
            jacp[:2, columns] = LINEAR_XY

    model = SimpleNamespace(nv=8, jnt_dofadr=np.arange(8), actuator_trnid=np.arange(8)[:, None],
                            body=lambda name: SimpleNamespace(id=int(name == "right-foot")))
    reader = SimpleNamespace(read=lambda model, live: np.array(loads))
    monkeypatch.setattr(stance_moment, "FootContactLoads", lambda model: reader)
    monkeypatch.setattr(stance_moment.robot, "digit_id",
                        lambda model, kind, name: MOTORS.index(name))
    monkeypatch.setattr(stance_moment.mujoco, "mj_jacBody", fill_jacobian)
    config = dict(version="stance-moment-v1", kp_nm_per_rad=100., kd_nm_s_per_rad=10.,
                  limit_nm=20., load_scale_n=400., above_speed_m_s=1., **options)
    return stance_moment.StanceYawMoment(model, config, 2.), live


def compare_reserve(
        monkeypatch: pytest.MonkeyPatch, reserve: dict[str, object], loads: tuple[float, float],
        heading_rad: float, yaw_rate_rad_s: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], SimpleNamespace]:
    """Return the parent torque, reserve torque, diagnostics and live state."""
    torque = np.linspace(-1., 1., 8)
    caps = np.full(8, 200.)
    base, base_live = stance_fixture(monkeypatch, loads)
    parent = base.update(base_live, torque, MOTORS, caps, heading_rad, yaw_rate_rad_s)
    control, live = stance_fixture(monkeypatch, loads, reserve=reserve)
    applied = control.update(live, torque, MOTORS, caps, heading_rad, yaw_rate_rad_s)
    assert list(base.last) == BASE_KEYS
    assert list(control.last) == BASE_KEYS + RESERVE_KEYS
    assert {key: control.last[key] for key in BASE_KEYS} == base.last
    return parent, applied, control.last, live


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("allocation, weights", [
    ("loaded", (.75, .25)),
    ("opposite", (.25, .75)),
])
def test_reserve_direction_and_relative_allocation(
        monkeypatch: pytest.MonkeyPatch, sign: float, allocation: str,
        weights: tuple[float, float]) -> None:
    """Check the previewed moment sign and both angular allocations."""
    parent, applied, last, live = compare_reserve(
        monkeypatch, reserve_settings(allocation), (300., 100.), sign * .1, sign * .5)
    # The previewed heading is halfway between the start and full thresholds.
    expected = sign * 20. * np.concatenate([weight * ANGULAR_Z for weight in weights])
    np.testing.assert_allclose(applied - parent, expected)
    assert last["reserve_nm"] == pytest.approx(-sign * 20.)
    assert last["reserve_peak_nm"] == pytest.approx(abs(expected).max())
    assert last["reserve_clips"] == 0
    assert live.jacobian_feet == [0, 1]


def test_opposite_reserve_uses_the_unloaded_leg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that single support routes the reserve to the other leg at the schedule cap."""
    parent, applied, last, live = compare_reserve(
        monkeypatch, reserve_settings("opposite"), (400., 0.), .3, 0.)
    assert last["requested_moment_nm"] == -20.
    np.testing.assert_array_equal(applied[:4], parent[:4])
    np.testing.assert_allclose(applied[4:] - parent[4:], 40. * ANGULAR_Z)
    assert live.jacobian_feet == [0, 1]


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("force_ratio, forces", [(1., (75., 10.)), (.2, (60., 10.))])
def test_lever_reserve_sign_and_force_bound(
        monkeypatch: pytest.MonkeyPatch, sign: float, force_ratio: float,
        forces: tuple[float, float]) -> None:
    """Check tangential force directions and the per-foot load bound."""
    reserve = reserve_settings("lever", force_ratio=force_ratio)
    parent, applied, last, live = compare_reserve(
        monkeypatch, reserve, (300., 100.), sign * .1, sign * .5)
    tangents = np.array([[-1., 0.], [.8, .6]])
    expected = np.concatenate([sign * force * tangent @ LINEAR_XY
                               for force, tangent in zip(forces, tangents)])
    np.testing.assert_allclose(applied - parent, expected)
    assert last["reserve_nm"] == pytest.approx(-sign * 20.)
    assert live.jacobian_feet == [0, 1]


def test_lever_reserve_is_zero_at_zero_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a foot below the COM leaves the parent command unchanged."""
    control, live = stance_fixture(monkeypatch, (400., 0.), reserve=reserve_settings("lever"))
    live.xpos[:, :2] = live.subtree_com[0, :2]
    applied = control.update(live, np.zeros(8), MOTORS, np.full(8, 200.), .3, 0.)
    np.testing.assert_array_equal(applied, np.concatenate([20. * ANGULAR_Z, np.zeros(4)]))
    assert [control.last[key] for key in RESERVE_KEYS] == [-40., 0., 0]


@pytest.mark.parametrize("sign", [1., -1.])
def test_blend_averages_separately_clipped_paths(
        monkeypatch: pytest.MonkeyPatch, sign: float) -> None:
    """Check asymmetric saturation against both paths, pre-clip mixing and split moments."""
    caps = np.array([20., 20., 10., 2., 5., 4., 20., 20.])

    def run(allocation: str, moment_nm: float = 40.) -> tuple[np.ndarray, dict[str, float]]:
        """Return the torque and diagnostics of one allocation with zero input torque."""
        reserve = reserve_settings(allocation, moment_nm=moment_nm)
        if allocation != "loaded":
            reserve["force_ratio"] = .25
        control, live = stance_fixture(monkeypatch, (300., 100.), reserve=reserve)
        applied = control.update(live, np.zeros(8), MOTORS, caps, sign * .3, 0.)
        assert live.jacobian_feet == [0, 1]
        return applied, control.last

    (loaded, loaded_last), (lever, lever_last) = run("loaded"), run("lever")
    blend, last = run("blend")
    np.testing.assert_allclose(loaded, sign * np.array([4.5, 20., 9., 2., 1.5, 4., 3., .75]))
    np.testing.assert_allclose(
        lever, sign * np.array([-6., 0., -10., -2., 5., 4., 11.4, 6.25]), atol=1e-12)
    np.testing.assert_allclose(
        blend, sign * np.array([-.75, 10., -.5, 0., 3.25, 4., 7.2, 3.5]), atol=1e-12)
    np.testing.assert_array_equal(blend, (loaded + lever) / 2)
    # The force bound and motor caps separate the blend from each shortcut.
    parent = sign * np.array([1.5, 15., 3., .75, .5, 4., 1., .25])
    mixed = sign * np.array([-2.25, 7.5, -15.75, -10.5, 3.7, 6., 6.2, 3.25])
    preclip = np.clip(parent + mixed, -caps, caps)
    split = run("loaded", 20.)[0] + run("lever", 20.)[0] - parent
    for shortcut, motors in ((loaded, [0, 1, 2, 3, 4, 6, 7]), (lever, [0, 1, 2, 3, 4, 6, 7]),
                             (preclip, [1, 2, 3, 4]), (split, [0, 1, 2, 3, 4])):
        assert np.flatnonzero(~np.isclose(blend, shortcut)).tolist() == motors
    assert [row["reserve_clips"] for row in (loaded_last, lever_last, last)] == [3, 4, 5]
    assert [row["torque_limit_events"] for row in (loaded_last, lever_last, last)] == [1, 1, 1]
    assert last["reserve_nm"] == -sign * 40.
    assert last["reserve_peak_nm"] == pytest.approx(6.2)


@pytest.mark.parametrize("foot, expected", [
    (0, [-8., 0., -46., -29.]),
    (1, [14.8, 24., 24.8, 13.]),
])
def test_blend_single_support_changes_only_the_loaded_leg(
        monkeypatch: pytest.MonkeyPatch, foot: int, expected: list[float]) -> None:
    """Check both full-moment paths on one loaded foot and exact parity on the other."""
    loads = (400., 0.) if foot == 0 else (0., 400.)
    parent, applied, last, live = compare_reserve(
        monkeypatch, reserve_settings("blend"), loads, .3, 0.)
    own, other = slice(4 * foot, 4 * foot + 4), slice(4 - 4 * foot, 8 - 4 * foot)
    np.testing.assert_allclose(applied[own] - parent[own], expected, atol=1e-12)
    np.testing.assert_array_equal(applied[other], parent[other])
    assert last["reserve_clips"] == 0
    assert live.jacobian_feet == [foot]


def test_blend_preserves_non_proximal_torque(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that toe torques pass through and proximal entries follow their motor names."""
    names = ["left-toe-A", *MOTORS[:4], "right-toe-A", *MOTORS[4:]]
    proximal = [1, 2, 3, 4, 6, 7, 8, 9]
    torque = np.full(10, 7.)
    caps = np.full(10, 200.)
    caps[[0, 5]] = 1.
    reserve = reserve_settings("blend")
    control, live = stance_fixture(monkeypatch, (300., 100.), reserve=reserve)
    applied = control.update(live, torque, names, caps, .3, 0.)
    reference, live = stance_fixture(monkeypatch, (300., 100.), reserve=reserve)
    expected = reference.update(live, torque[proximal], MOTORS, caps[proximal], .3, 0.)
    np.testing.assert_array_equal(applied[[0, 5]], [7., 7.])
    np.testing.assert_array_equal(torque, np.full(10, 7.))
    np.testing.assert_array_equal(applied[proximal], expected)
    assert np.all(applied[proximal] != 7.)


def test_blend_keeps_the_loaded_path_at_zero_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that only the lever path vanishes for a foot below the COM."""
    control, live = stance_fixture(monkeypatch, (400., 0.), reserve=reserve_settings("blend"))
    live.xpos[:, :2] = live.subtree_com[0, :2]
    applied = control.update(live, np.zeros(8), MOTORS, np.full(8, 200.), .3, 0.)
    np.testing.assert_allclose(applied, np.concatenate([40. * ANGULAR_Z, np.zeros(4)]))
    assert [control.last[key] for key in RESERVE_KEYS] == [-40., pytest.approx(20.), 0]


@pytest.mark.parametrize("allocation", ["loaded", "opposite", "lever", "blend"])
@pytest.mark.parametrize("heading, rate", [(.05, 0.), (.1, 0.), (.15, -1.), (-.15, 1.)])
def test_reserve_before_trigger_keeps_parent_torque(
        monkeypatch: pytest.MonkeyPatch, allocation: str, heading: float, rate: float) -> None:
    """Check exact parent identity up to the previewed threshold."""
    parent, applied, last, live = compare_reserve(
        monkeypatch, reserve_settings(allocation), (300., 100.), heading, rate)
    np.testing.assert_array_equal(applied, parent)
    assert [last[key] for key in RESERVE_KEYS] == [0., 0., 0]


@pytest.mark.parametrize("allocation", ["loaded", "opposite", "lever", "blend"])
def test_reserve_at_zero_load_returns_the_input_torque(
        monkeypatch: pytest.MonkeyPatch, allocation: str) -> None:
    """Check flight identity and the populated raw reserve request."""
    control, live = stance_fixture(monkeypatch, (0., 0.), reserve=reserve_settings(allocation))
    torque = np.linspace(-1., 1., 8)
    assert control.update(live, torque, MOTORS, np.full(8, 200.), .3, 0.) is torque
    assert list(control.last.values()) == [-20., 0., 0., 0, -40., 0., 0]
    assert live.jacobian_feet == []


@pytest.mark.parametrize("sign", [1., -1.])
def test_reserve_clips_after_the_parent_command(
        monkeypatch: pytest.MonkeyPatch, sign: float) -> None:
    """Check separate parent and reserve clipping against the same caps."""
    torque = np.zeros(8)
    caps = np.tile([5., 15., 20., 10.], 2)
    base, base_live = stance_fixture(monkeypatch, (400., 0.))
    parent = base.update(base_live, torque, MOTORS, caps, sign * .3, 0.)
    control, live = stance_fixture(monkeypatch, (400., 0.), reserve=reserve_settings())
    applied = control.update(live, torque, MOTORS, caps, sign * .3, 0.)
    np.testing.assert_allclose(parent, sign * np.array([2., 15., 4., 1., 0., 0., 0., 0.]))
    np.testing.assert_allclose(applied, sign * np.array([5., 15., 12., 3., 0., 0., 0., 0.]))
    assert base.last["torque_limit_events"] == 1
    assert control.last["torque_limit_events"] == 1
    assert control.last["reserve_peak_nm"] == pytest.approx(8.)
    assert control.last["reserve_clips"] == 2


@pytest.mark.parametrize("reserve", [
    reserve_settings(),
    reserve_settings("opposite"),
    reserve_settings("lever"),
    reserve_settings("blend"),
    reserve_settings(start_rad=1, full_rad=2, moment_nm=40),
])
def test_reserve_configuration_accepts_valid_values(
        monkeypatch: pytest.MonkeyPatch, reserve: dict[str, object]) -> None:
    """Check every allocation and integer JSON values."""
    control, _ = stance_fixture(monkeypatch, (0., 0.), reserve=reserve)
    assert control.reserve == reserve


@pytest.mark.parametrize("reserve", [
    None,
    [],
    {},
    reserve_settings("unknown"),
    reserve_settings(extra=1.),
    reserve_settings(force_ratio=.5),
    {**reserve_settings(), "allocation": "lever"},
    {**reserve_settings(), "allocation": "blend"},
    reserve_settings(preview_s=0.),
    reserve_settings(start_rad=0.),
    reserve_settings(start_rad=.2),
    reserve_settings(start_rad=.3),
    *[reserve_settings(moment_nm=value)
      for value in (0., -1., float("nan"), float("inf"), 10**400, True, "40", None)],
    *[reserve_settings(allocation, force_ratio=value) for allocation in ("lever", "blend")
      for value in (0., 1.1, True, "0.5")],
])
def test_reserve_configuration_rejects_invalid_values(
        monkeypatch: pytest.MonkeyPatch, reserve: object) -> None:
    """Check that construction rejects malformed reserve settings."""
    with pytest.raises(ValueError, match="reserve"):
        stance_fixture(monkeypatch, (0., 0.), reserve=reserve)


SHEAR_KEYS = ["shear_peak_nm", "shear_requested_nm", "shear_scale"]
SHEAR_TANGENT = np.array([-.8, .6])
# Hinge torque per newton of adverse force removed at the default contact offset.
SHEAR_UNIT = np.array([.16, -.22, -.28, -.18])


def shear_settings(**overrides: object) -> dict[str, object]:
    """Return a shear object with optional overrides."""
    settings = dict(fraction=.5, preview_s=.1, start_rad=.1, full_rad=.2, force_ratio=1.)
    return {**settings, **overrides}


def shear_contact(body: int, tangential_n: float, *, normal_n: float = 300.,
                  radial_n: float = 0., couple_nm: float = 0., reverse: bool = False,
                  efc_address: int = 0,
                  offset: tuple[float, float] = (.3, .4)) -> SimpleNamespace:
    """Return one contact whose solved wrench gives the stated world force on the foot."""
    sign = -1. if reverse else 1.
    frame = np.array([[0., 0., sign], [1., 0., 0.], [0., sign, 0.]])
    horizontal = tangential_n * SHEAR_TANGENT + radial_n * np.array([.6, .8])
    force = np.array([*horizontal, normal_n])
    wrench = sign * np.concatenate([frame @ force, frame @ np.array([0., 0., couple_nm])])
    first, second = (body, 0) if reverse else (0, body)
    return SimpleNamespace(geom1=first, geom2=second, efc_address=efc_address,
                           frame=frame.ravel(), wrench=wrench,
                           pos=np.array([1. + offset[0], 2. + offset[1], 0.]))


def run_shear(
        monkeypatch: pytest.MonkeyPatch, contacts: list[SimpleNamespace],
        heading_rad: float = .1, yaw_rate_rad_s: float = .5, caps: np.ndarray | None = None,
        **overrides: object,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], list[int]]:
    """Return the parent torque, shear torque, diagnostics and corrected bodies."""
    torque = np.zeros(8)
    caps = np.full(8, 200.) if caps is None else caps
    bodies = []

    def fill_wrench(model: object, data: SimpleNamespace, index: int, out: np.ndarray) -> None:
        """Write the fixed wrench of one contact."""
        out[:] = data.contact[index].wrench

    def fill_translation(model: object, data: SimpleNamespace, jacp: np.ndarray, jacr: None,
                         point: np.ndarray, body: int) -> None:
        """Write the fixed translational Jacobian of one contacting foot."""
        assert jacr is None
        assert any(np.array_equal(point, contact.pos) for contact in data.contact)
        bodies.append(body)
        jacp[:] = 0.
        jacp[:2, 4 * (body - 1):4 * body] = LINEAR_XY

    base, base_live = stance_fixture(monkeypatch, (300., 100.))
    parent = base.update(base_live, torque, MOTORS, caps, heading_rad, yaw_rate_rad_s)
    control, live = stance_fixture(monkeypatch, (300., 100.), shear=shear_settings(**overrides))
    # Bodies are world, left foot, right foot and an unrelated link, with one geom each.
    control.model.geom_bodyid = np.arange(4)
    control.loads.side_by_body = np.array([-1, 0, 1, -1])
    live.contact = contacts
    monkeypatch.setattr(stance_moment.mujoco, "mj_contactForce", fill_wrench)
    monkeypatch.setattr(stance_moment.mujoco, "mj_jac", fill_translation)
    applied = control.update(live, torque, MOTORS, caps, heading_rad, yaw_rate_rad_s)
    assert list(base.last) == BASE_KEYS
    assert list(control.last) == BASE_KEYS + SHEAR_KEYS
    assert {key: control.last[key] for key in BASE_KEYS} == base.last
    np.testing.assert_array_equal(torque, np.zeros(8))
    return parent, applied, control.last, bodies


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("reverse", [False, True])
def test_shear_opposes_adverse_force_for_both_geom_orders(
        monkeypatch: pytest.MonkeyPatch, sign: float, reverse: bool) -> None:
    """Check the correction sign, half ramp and exclusion of radial force."""
    contact = shear_contact(1, sign * 40., radial_n=10., reverse=reverse)
    parent, applied, last, bodies = run_shear(monkeypatch, [contact], sign * .1, sign * .5)
    np.testing.assert_allclose(applied[:4] - parent[:4], sign * 10. * SHEAR_UNIT)
    np.testing.assert_array_equal(applied[4:], parent[4:])
    assert [last[key] for key in SHEAR_KEYS] == pytest.approx([2.8, -sign * 5., 1.])
    assert bodies == [1]


def test_shear_force_is_bounded_by_each_normal_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the normal-force bound applies separately to each contact."""
    contacts = [shear_contact(1, 40., normal_n=300.), shear_contact(2, 40., normal_n=1000.)]
    parent, applied, last, bodies = run_shear(monkeypatch, contacts, force_ratio=.02)
    expected = np.concatenate([6. * SHEAR_UNIT, 10. * SHEAR_UNIT])
    np.testing.assert_allclose(applied - parent, expected)
    assert [last[key] for key in SHEAR_KEYS] == pytest.approx([2.8, -8., 1.])
    assert bodies == [1, 2]


@pytest.mark.parametrize("opposing_n, couple_nm, size_n", [
    (-20., 0., 5.),
    (-20., -5., 2.5),
    (0., 20., 10.),
])
def test_shear_scales_with_the_net_adverse_moment(
        monkeypatch: pytest.MonkeyPatch, opposing_n: float, couple_nm: float,
        size_n: float) -> None:
    """Check partial cancellation by the other foot, contact torque and the unit bound."""
    contacts = [shear_contact(1, 40.), shear_contact(2, opposing_n, couple_nm=couple_nm)]
    parent, applied, last, bodies = run_shear(monkeypatch, contacts)
    np.testing.assert_allclose(applied[:4] - parent[:4], size_n * SHEAR_UNIT)
    np.testing.assert_array_equal(applied[4:], parent[4:])
    assert last["shear_requested_nm"] == pytest.approx(-.5 * size_n)
    assert bodies == [1]


@pytest.mark.parametrize("heading, rate, contacts", [
    (.3, -.5, [shear_contact(1, 40.)]),
    (.3, 0., [shear_contact(1, 40.)]),
    (.05, .1, [shear_contact(1, 40.)]),
    (.1, .5, []),
    (.1, .5, [shear_contact(1, -40.)]),
    (.1, .5, [shear_contact(1, 40.), shear_contact(2, -60.)]),
    (.1, .5, [shear_contact(1, 40., couple_nm=-25.)]),
    (.1, .5, [shear_contact(1, 40., couple_nm=20., offset=(0., 0.))]),
    (.1, .5, [shear_contact(1, 40., efc_address=-1)]),
    (.1, .5, [shear_contact(1, 40., normal_n=0.)]),
    (.1, .5, [shear_contact(3, 40.)]),
], ids=["inward", "no-rate", "below-start", "no-contact", "helpful", "net-helpful",
        "torque-helpful", "zero-radius", "inactive", "no-normal", "other-body"])
def test_shear_without_a_net_adverse_outward_case_keeps_parent_torque(
        monkeypatch: pytest.MonkeyPatch, heading: float, rate: float,
        contacts: list[SimpleNamespace]) -> None:
    """Check exact parent identity and neutral diagnostics for every inactive case."""
    parent, applied, last, bodies = run_shear(monkeypatch, contacts, heading, rate)
    np.testing.assert_array_equal(applied, parent)
    assert [last[key] for key in SHEAR_KEYS] == [0., 0., 1.]
    assert bodies == []


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("first_cap, scale", [(1.525, .25), (1., 0.)])
def test_shear_shares_the_smallest_drive_headroom(
        monkeypatch: pytest.MonkeyPatch, sign: float, first_cap: float, scale: float) -> None:
    """Check one common multiplier across both legs, including a saturated parent drive."""
    caps = np.full(8, 200.)
    # The last drive alone would allow half of the correction.
    caps[[0, 7]] = first_cap, .2625
    contacts = [shear_contact(1, sign * 40.), shear_contact(2, sign * 20.)]
    parent, applied, last, bodies = run_shear(
        monkeypatch, contacts, sign * .1, sign * .5, caps)
    expected = sign * scale * np.concatenate([10. * SHEAR_UNIT, 5. * SHEAR_UNIT])
    np.testing.assert_allclose(applied - parent, expected, atol=1e-12)
    assert np.all(abs(applied) <= caps)
    assert [last[key] for key in SHEAR_KEYS] == pytest.approx(
        [scale * 2.8, -sign * scale * 7.5, scale])
    assert bodies == [1, 2]


def test_shear_at_zero_load_returns_the_input_torque(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check flight identity and neutral diagnostics without reading contacts."""
    control, live = stance_fixture(monkeypatch, (0., 0.), shear=shear_settings())
    torque = np.linspace(-1., 1., 8)
    assert control.update(live, torque, MOTORS, np.full(8, 200.), .1, .5) is torque
    assert list(control.last) == BASE_KEYS + SHEAR_KEYS
    assert [control.last[key] for key in SHEAR_KEYS] == [0., 0., 1.]


@pytest.mark.parametrize("shear", [
    shear_settings(),
    shear_settings(fraction=1, preview_s=1, start_rad=0, full_rad=.5, force_ratio=1),
])
def test_shear_configuration_accepts_valid_values(
        monkeypatch: pytest.MonkeyPatch, shear: dict[str, object]) -> None:
    """Check inclusive bounds and integer JSON values."""
    control, _ = stance_fixture(monkeypatch, (0., 0.), shear=shear)
    assert control.shear == shear
    assert control.shear is not shear


@pytest.mark.parametrize("shear", [
    None,
    [],
    {},
    {key: value for key, value in shear_settings().items() if key != "fraction"},
    shear_settings(extra=1.),
    *[shear_settings(fraction=value)
      for value in (0., -1., 1.1, float("nan"), float("inf"), 10**400, True, "0.5", None)],
    *[shear_settings(preview_s=value) for value in (0., 1.1, True)],
    *[shear_settings(force_ratio=value) for value in (0., 1.1, True)],
    *[shear_settings(start_rad=value) for value in (-.1, .2, .3, False)],
    shear_settings(full_rad=.6),
])
def test_shear_configuration_rejects_invalid_values(
        monkeypatch: pytest.MonkeyPatch, shear: object) -> None:
    """Check that construction rejects malformed shear settings."""
    with pytest.raises(ValueError, match="shear"):
        stance_fixture(monkeypatch, (0., 0.), shear=shear)


def test_shear_and_reserve_are_mutually_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that two individually valid optional objects cannot coexist."""
    with pytest.raises(ValueError, match="at most one"):
        stance_fixture(monkeypatch, (0., 0.), shear=shear_settings(), reserve=reserve_settings())


def compare_relief(
        monkeypatch: pytest.MonkeyPatch, torque: np.ndarray, heading_rad: float = .1,
        yaw_rate_rad_s: float = .2, *, fraction: float = .5, caps: np.ndarray | None = None,
        loads: tuple[float, float] = (300., 100.), names: list[str] = MOTORS,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return the parent torque, relieved torque and diagnostics after isolation checks."""
    caps = np.full(len(names), 200.) if caps is None else caps
    original = torque.copy()
    base, live = stance_fixture(monkeypatch, loads)
    parent = base.update(live, torque, names, caps, heading_rad, yaw_rate_rad_s)
    control, live = stance_fixture(monkeypatch, loads, relief_fraction=fraction)
    applied = control.update(live, torque, names, caps, heading_rad, yaw_rate_rad_s)
    others = [i for i, name in enumerate(names) if not name.endswith("hip-yaw")]
    np.testing.assert_array_equal(applied[others], parent[others])
    np.testing.assert_array_equal(torque, original)
    assert list(base.last) == BASE_KEYS
    assert list(control.last) == [*BASE_KEYS, "relief_peak_nm"]
    assert {key: control.last[key] for key in BASE_KEYS} == base.last
    assert type(control.last["relief_peak_nm"]) is float
    return parent, applied, control.last


@pytest.mark.parametrize("sign", [1., -1.])
def test_relief_sign_partial_ramp_and_tracker_bound(
        monkeypatch: pytest.MonkeyPatch, sign: float) -> None:
    """Check both turn directions at half ramp with hip-yaw motors found by name."""
    names = ["left-toe-A", *reversed(MOTORS), "right-toe-A"]
    left, right = names.index("left-hip-yaw"), names.index("right-hip-yaw")
    torque = np.full(10, -sign * 5.)
    torque[right] = -sign * .5
    parent, applied, last = compare_relief(
        monkeypatch, torque, sign * .1, sign * .2, names=names)
    # Yaw contributions of 9 and 3 Nm allow 2.25 and 0.75 Nm, and the right tracker has 0.5 Nm.
    expected = np.zeros(10)
    expected[[left, right]] = sign * 2.25, sign * .5
    np.testing.assert_allclose(applied - parent, expected)
    assert last["relief_peak_nm"] == pytest.approx(2.25)


def test_relief_full_ramp_accepts_integer_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that full relief is bounded by the tracker and by the yaw contribution."""
    torque = np.zeros(8)
    torque[[1, 5]] = -5., -8.
    parent, applied, last = compare_relief(monkeypatch, torque, .1, 1., fraction=1)
    np.testing.assert_allclose(parent[[1, 5]], [10., -3.])
    np.testing.assert_allclose(applied[[1, 5]], [15., 2.])
    assert last["relief_peak_nm"] == pytest.approx(5.)


@pytest.mark.parametrize("sign", [1., -1.])
def test_relief_is_clipped_and_keeps_parent_limit_events(
        monkeypatch: pytest.MonkeyPatch, sign: float) -> None:
    """Check the applied peak at the caps and the event count of the parent request."""
    torque, caps = np.zeros(8), np.full(8, 200.)
    torque[[1, 5]] = -sign * 5., -sign * .5
    caps[[1, 5]] = 5., 2.
    parent, applied, last = compare_relief(
        monkeypatch, torque, sign * .1, sign * .2, caps=caps)
    np.testing.assert_allclose(parent[[1, 5]], [sign * 4., sign * 2.])
    np.testing.assert_allclose(applied[[1, 5]], [sign * 5., sign * 2.])
    assert last["relief_peak_nm"] == pytest.approx(1.)
    assert last["torque_limit_events"] == 1


def test_relief_ignores_the_unloaded_leg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that only the loaded hip yaw is relieved in single support."""
    parent, applied, last = compare_relief(monkeypatch, np.full(8, -5.), loads=(400., 0.))
    assert applied[1] - parent[1] == pytest.approx(3.)
    np.testing.assert_array_equal(applied[4:], np.full(4, -5.))
    assert last["relief_peak_nm"] == pytest.approx(3.)


@pytest.mark.parametrize("heading, rate, tracking_nm, loads", [
    (.1, -.2, -5., (300., 100.)),
    (.3, 0., -5., (300., 100.)),
    (.05, .1, -5., (300., 100.)),
    (.1, .2, 5., (300., 100.)),
    (.1, .2, -5., (0., 0.)),
], ids=["inward", "no-rate", "below-start", "aligned-tracker", "flight"])
def test_inactive_relief_keeps_parent_torque(
        monkeypatch: pytest.MonkeyPatch, heading: float, rate: float, tracking_nm: float,
        loads: tuple[float, float]) -> None:
    """Check exact parent identity and a zero peak for every inactive case."""
    parent, applied, last = compare_relief(
        monkeypatch, np.full(8, tracking_nm), heading, rate, loads=loads)
    np.testing.assert_array_equal(applied, parent)
    assert last["relief_peak_nm"] == 0.


@pytest.mark.parametrize("fraction", [
    None, True, "0.5", [], 0, 0., -.1, 1.1, 10**400, float("nan"), float("inf"),
])
def test_relief_rejects_invalid_fractions(
        monkeypatch: pytest.MonkeyPatch, fraction: object) -> None:
    """Check that construction rejects values outside the numeric domain."""
    with pytest.raises(ValueError, match="relief_fraction"):
        stance_fixture(monkeypatch, (0., 0.), relief_fraction=fraction)


@pytest.mark.parametrize("other", [
    {"reserve": reserve_settings()}, {"shear": shear_settings()},
])
def test_relief_excludes_reserve_and_shear(
        monkeypatch: pytest.MonkeyPatch, other: dict[str, object]) -> None:
    """Check that relief cannot coexist with another optional setting."""
    with pytest.raises(ValueError, match="at most one"):
        stance_fixture(monkeypatch, (0., 0.), relief_fraction=.5, **other)
