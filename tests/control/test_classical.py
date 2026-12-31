"""Classical contact control and its speed feedback configuration."""

from copy import deepcopy
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from src import robot
from src.control.traction import SupportDamping
from src.learning.baselines import baseline_policy, make_baseline
from src.learning.env import LocomotionEnv
from src.learning.rollout import run_episode
from src.native import _alip
from src.walking import method_config
from src.paths import feedback_config, ROOT
from src.simulation.contacts import record_loads


def contact_configuration():
    return method_config("alip-fb", "demo")["control"][
        "native_yaw_control"
    ]


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros(2, dtype=np.float32),
                                  np.zeros(4)[::2], np.array([0., .05]),
                                  np.array([0., np.nan])])
def test_native_yaw_boundary_rejects_invalid_buffers_without_committing(bad):
    controller = _alip.AlipController()
    controller.external_hip_yaw_target = np.array([.02, -.01])
    with pytest.raises(ValueError):
        controller.external_hip_yaw_target = bad
    np.testing.assert_array_equal(controller.external_hip_yaw_target, [.02, -.01])
    copy = controller.external_hip_yaw_target
    copy[:] = 0
    np.testing.assert_array_equal(controller.external_hip_yaw_target, [.02, -.01])


@pytest.mark.parametrize("speed", [2., 2.25])
def test_disabled_contact_adapter_preserves_real_lower_speed_trajectory(speed):
    control = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    modified = deepcopy(control)
    modified["native_yaw_control"] = contact_configuration()
    settings = dict(desired_velocity=[speed, 0.], max_steps=110, seed=139,
                    initial_velocity_noise=.02)
    a, b = [
        make_baseline("alip-straight", control_config=c, **settings) for c in (control, modified)
    ]
    np.testing.assert_array_equal(a.reset(), b.reset())
    pa, pb = baseline_policy(a), baseline_policy(b)
    for _ in range(110):
        sa, _, da = a.step(pa(a._state()))
        sb, _, db = b.step(pb(b._state()))
        np.testing.assert_array_equal(sa, sb)
        np.testing.assert_array_equal(a.physics.d.ctrl, b.physics.d.ctrl)
        assert da == db
        if da:
            break
    np.testing.assert_array_equal(a.target_bounds, b.target_bounds)
    np.testing.assert_array_equal(a.pd.torque_limits, b.pd.torque_limits)


def test_active_native_contact_targets_reach_native_pose_and_bounded_effort():
    control = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    control["walking_parameters"].update(time_step_period_=.22, zH_=.9)
    control["native_yaw_control"] = contact_configuration()
    env = make_baseline("alip-straight", control_config=control, desired_velocity=[2.5, 0.],
                        max_steps=15, seed=139, initial_velocity_noise=.02)
    env.reset()
    policy = baseline_policy(env)
    nonzero = False
    for _ in range(15):
        _, _, done = env.step(policy(env._state()))
        target = env.gait.controller.external_hip_yaw_target
        np.testing.assert_array_equal(env.gait.target_position[[1, 7]], target)
        assert abs(target).max() <= .04
        assert env.gait.controller.external_hip_yaw_weight == 1
        nonzero |= bool(np.any(target != 0))
        if done:
            break
    assert nonzero
    assert env.effective_configuration()["torque_source"] == "native"
    env.reset()
    assert env.gait.native_yaw_control.rate == pytest.approx(env._yaw_rate())
    env.gait.initialize()
    assert env.gait.native_yaw_control.rate is None
    assert env.gait.controller.external_hip_yaw_weight == 0


@pytest.mark.parametrize("side", [-1., 1.])
def test_fourier_reach_preserves_non_crossing_support(side):
    from src.reference.balance import _limit_planar_step

    landing = np.array([-.7, side * .48])
    _limit_planar_step(landing, .62)
    assert np.linalg.norm(landing) == pytest.approx(.62)
    assert landing[0] < 0 and landing[1] == side * .48
    inside = np.array([.35, side * .20])
    original = inside.copy()
    _limit_planar_step(inside, .62)
    np.testing.assert_array_equal(inside, original)


def test_native_stance_yaw_stiffness_is_reapplied_after_reset():
    config = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    config["walking_parameters"]["stance_hip_yaw_kp"] = 200.0
    env = make_baseline("alip-straight", control_config=config, max_steps=1)
    env.gait.controller.stance_hip_yaw_kp = 350.0
    env.reset()
    assert env.gait.controller.stance_hip_yaw_kp == 200.0
    with pytest.raises(ValueError):
        env.gait.controller.stance_hip_yaw_kp = -1.0
    assert env.gait.controller.stance_hip_yaw_kp == 200.0


@pytest.mark.parametrize("method", ["alip-straight", "pdpi", "mpc"])
def test_explicit_default_profile_preserves_trajectory_and_bounds(method):
    original = make_baseline(method, seed=71, max_steps=10)
    key = "tracking_config" if method == "alip-straight" else "feedback_config"
    gains = (original.gait.tracking.config if method == "alip-straight"
             else original.feedback_config)
    explicit = make_baseline(method, seed=71, max_steps=10,
                             control_config=original.control_config, **{key: gains})
    first = run_episode(original, baseline_policy(original))
    second = run_episode(explicit, baseline_policy(explicit))
    assert first == second
    np.testing.assert_array_equal(original.physics.d.qpos, explicit.physics.d.qpos)
    faster = make_baseline(method, seed=71, max_steps=10,
                           control_config=json.loads((ROOT / "tests/data/walking-2m.json").read_text()),
                           **{key: gains})
    assert faster.gait.controller.step_period == .24
    np.testing.assert_array_equal(original.target_bounds, faster.target_bounds)
    np.testing.assert_array_equal(original.pd.torque_limits, faster.pd.torque_limits)
    assert faster.control_dt == original.control_dt == .02
    run_episode(faster, baseline_policy(faster))
    faster.reset()
    assert faster.gait.controller.step_period == .24
    if method == "mpc":
        assert faster.gait.controller.enable_mpc
    if method != "alip-straight":
        assert baseline_policy(faster).integral == 0


def test_baseline_cli_records_applied_feedback_and_cadence(tmp_path):
    from src.commands.baseline import main

    feedback = feedback_config("classical")
    feedback["heading_kp"] = 1.0
    path = tmp_path / "feedback.json"
    path.write_text(json.dumps(feedback))
    output = tmp_path / "evaluation"
    assert main([
        "--reference", "mpc", "--seed", "71", "--episodes", "1", "--max-steps", "2",
        "--desired-velocity", "2", "0", "--control-config",
        str(ROOT / "tests/data/walking-2m.json"), "--feedback-config", str(path),
        "--output", str(output),
    ]) == 0
    effective = json.loads((output / "effective_config.json").read_text())
    assert effective["hand_feedback"] == feedback
    assert effective["native"]["time_step_period_"] == .24
    report = json.loads((output / "report.json").read_text())
    assert report["episodes"][0]["physics_steps"] == 80
    assert report["status"] == "complete"


PROXIMAL = np.array([0, 1, 2, 3, 6, 7, 8, 9])
TOES = np.array([4, 5, 10, 11])
LEG_NAMES = robot.MOTOR_NAMES[:12]
# Six free-base columns, then the twelve leg drives in motor order.
SLIP_JACOBIAN = np.zeros((3, 18))
SLIP_JACOBIAN[:2, :2] = np.eye(2)
SLIP_JACOBIAN[0, 6:] = .1 + .05 * np.arange(12)
SLIP_JACOBIAN[1, 6:] = .7 - .11 * np.arange(12)


def slip_contact(geom1, geom2, normal_n, efc_address=0):
    """Return a contact whose geometry index equals its body index."""
    return SimpleNamespace(geom1=geom1, geom2=geom2, normal_n=normal_n,
                           efc_address=efc_address, pos=np.zeros(3))


def slip_velocity(x, y):
    """Return generalized velocities whose contact points move with the free base, in m/s."""
    velocity = np.zeros(18)
    velocity[:2] = x, y
    return velocity


@pytest.fixture
def slip_model(monkeypatch):
    """Provide the model mapping and replace the MuJoCo reads with fabricated numbers."""
    bodies = {"left-foot": 1, "left-toe-roll": 2, "right-foot": 3, "right-toe-roll": 4}

    def contact_force(model, data, index, force):
        """Write the fabricated normal load."""
        force[:] = 0
        force[0] = data.contact[index].normal_n

    def jacobian(model, data, translational, rotational, point, body):
        """Give both sides the same point Jacobian."""
        translational[:] = SLIP_JACOBIAN

    monkeypatch.setattr(robot, "digit_id",
                        lambda model, kind, name: robot.MOTOR_NAMES.index(name))
    monkeypatch.setattr(mujoco, "mj_contactForce", contact_force)
    monkeypatch.setattr(mujoco, "mj_jac", jacobian)
    return SimpleNamespace(
        nbody=6, nv=18, geom_bodyid=np.arange(6), jnt_dofadr=np.arange(6, 18),
        actuator_trnid=np.column_stack((np.arange(12), np.full(12, -1))),
        body=lambda name: SimpleNamespace(id=bodies[name]),
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_foot_load_never_counts_as_support(slip_model: SimpleNamespace, value: float) -> None:
    """A nonfinite normal cannot substitute for no load or qualify a surface."""
    active = slip_contact(0, 1, value)
    data = SimpleNamespace(contact=[active], time=0.)
    support = SupportDamping(slip_model, "xy")
    physics = SimpleNamespace(m=slip_model, d=data)
    contacts = {}
    with pytest.raises(FloatingPointError, match="Non-finite contact force"):
        support.loads.read(slip_model, data)
    with pytest.raises(FloatingPointError, match="Non-finite contact force"):
        support.observe(data, np.zeros(18))
    with pytest.raises(FloatingPointError, match="Non-finite contact force"):
        record_loads(physics, support.loads, {0}, [("lane", -1, 1)], contacts)
    assert not contacts
    active.efc_address = -1
    data.contact.append(slip_contact(3, 0, 5.0))
    np.testing.assert_array_equal(support.loads.read(slip_model, data), [0., 5.])
    assert support.observe(data, np.zeros(18)) == (5., 0., 0., 0.)
    record_loads(physics, support.loads, {0}, [("lane", -1, 1)], contacts)
    assert list(contacts) == [("lane", 1)] and contacts["lane", 1]["force"] == 5.


@pytest.mark.parametrize("axes", ["x", "y", "xy"])
@pytest.mark.parametrize("loads, limited_n", [((100., 200.), 300.), ((300., 400.), 470.)])
@pytest.mark.parametrize("direction", [-1., 1.])
def test_support_damping_opposes_selected_slip_once(
    slip_model, axes, loads, limited_n, direction,
):
    """Check sign, component selection, load scaling and one-shot consumption."""
    damping = SupportDamping(slip_model, axes)
    data = SimpleNamespace(contact=[slip_contact(0, 1, loads[0]), slip_contact(4, 0, loads[1])])
    # Speeds of 0.2 and 0.5 m/s give half and full ramp values.
    force = .1 * limited_n * direction * np.array([-.5 * ("x" in axes), 1. * ("y" in axes)])
    expected = SLIP_JACOBIAN[:2, 6 + PROXIMAL].T @ force
    observed = damping.observe(data, slip_velocity(direction * .2, -direction * .5))
    total = sum(loads)
    np.testing.assert_allclose(observed, (total, .2 * total, .5 * total, abs(expected).max()))

    torque = np.linspace(-5., 5., 12)
    original = torque.copy()
    applied = damping.apply(torque, LEG_NAMES, np.full(12, 1000.))
    np.testing.assert_allclose(applied[PROXIMAL], original[PROXIMAL] + expected)
    np.testing.assert_array_equal(applied[TOES], original[TOES])
    np.testing.assert_array_equal(torque, original)
    assert damping.last_peak_nm == pytest.approx(abs(expected).max())
    assert damping.last_clips == 0
    np.testing.assert_array_equal(damping.apply(torque, LEG_NAMES, np.full(12, 1000.)), original)
    assert damping.last_peak_nm == 0


@pytest.mark.parametrize("contacts, speed, load_n", [
    ([], 1., 0.),
    ([slip_contact(0, 1, 0.)], 1., 0.),
    ([slip_contact(0, 1, 300., efc_address=-1)], 1., 0.),
    ([slip_contact(1, 3, 300.)], 1., 0.),
    ([slip_contact(0, 5, 300.)], 1., 0.),
    ([slip_contact(0, 1, 300.)], .04, 300.),
], ids=["flight", "zero-load", "inactive", "self", "non-foot", "deadband"])
def test_support_damping_leaves_effort_without_loaded_slip(slip_model, contacts, speed, load_n):
    """Keep the incoming command when there is no qualifying slip."""
    damping = SupportDamping(slip_model, "xy")
    loaded = SimpleNamespace(contact=[slip_contact(0, 1, 300.)])
    assert damping.observe(loaded, slip_velocity(1., 1.))[3] > 0
    # The newer observation must also replace the earlier pending change.
    observed = damping.observe(SimpleNamespace(contact=contacts), slip_velocity(speed, speed))
    np.testing.assert_allclose(observed, (load_n, load_n * speed, load_n * speed, 0.))
    torque = np.full(12, 3.)
    np.testing.assert_array_equal(damping.apply(torque, LEG_NAMES, np.full(12, 2.)), torque)
    assert (damping.last_peak_nm, damping.last_clips) == (0., 0)


def test_support_damping_clips_proximal_effort_and_resets(slip_model):
    """Clip only the direct hinges and discard pending effort on reset."""
    damping = SupportDamping(slip_model, "x")
    data = SimpleNamespace(contact=[slip_contact(0, 1, 470.)])
    torque, caps = np.full(12, 1.5), np.full(12, 2.)
    # The smallest requested change is -4.7 Nm, so every proximal command reaches -2 Nm.
    damping.observe(data, slip_velocity(1., 0.))
    applied = damping.apply(torque, LEG_NAMES, caps)
    np.testing.assert_array_equal(applied[PROXIMAL], -2.)
    np.testing.assert_array_equal(applied[TOES], 1.5)
    assert damping.last_peak_nm == pytest.approx(3.5)
    assert damping.last_clips == 8

    damping.observe(data, slip_velocity(1., 0.))
    damping.reset()
    assert (damping.last_peak_nm, damping.last_clips) == (0., 0)
    np.testing.assert_array_equal(damping.apply(torque, LEG_NAMES, caps), torque)


@pytest.mark.parametrize("bad", [None, "", "z", "yx", True, ["x"]])
def test_support_damping_rejects_invalid_configuration(bad):
    """Reject unsupported axis selections at construction."""
    control = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    control["support_damping"] = bad
    with pytest.raises(ValueError, match="support_damping"):
        LocomotionEnv(control_config=control)


def test_support_damping_is_explicit_in_the_effective_settings():
    """Keep the feature off by default and identify the selected axes when enabled."""
    control = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    parent = LocomotionEnv(control_config=control)
    assert parent.support_damping is None
    assert "support_damping" not in parent.effective_configuration()
    changed = LocomotionEnv(control_config={**control, "support_damping": "xy"})
    assert changed.effective_configuration()["support_damping"] == "xy"
    np.testing.assert_array_equal(changed.support_damping.axis_mask, (1., 1.))


def test_alip_fb_clears_native_yaw_weight_on_deceleration():
    """A low-speed step after high-speed contact control must use regular heading feedback."""
    from src.walking import make_walker

    env, _ = make_walker(method_config("alip-fb"), dict(desired_velocity=[1., 0.]))
    env.reset()
    for speed, weight in [(3., 1.), (2.375, .5), (2.25, 0.)]:
        env._apply_gait(speed)
        assert env.gait.controller.external_hip_yaw_weight == pytest.approx(weight)


@pytest.mark.parametrize("method", ["alip-mpc", "alip-pdpi"])
def test_reusing_walker_clears_speed_integral(method):
    """A second episode must start with the same PI history as the first."""
    from src.walking import make_walker

    env, policy = make_walker(method_config(method), dict(desired_velocity=[1., 0.]))
    state = env.reset()
    initial = policy(state)
    moving = state.copy()
    moving[47], moving[63] = -.2, 1.
    policy(moving)
    assert env.feedback.integral > 0
    env.reset()
    np.testing.assert_array_equal(policy(state), initial)
