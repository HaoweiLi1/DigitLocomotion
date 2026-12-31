"""Speed schedules give each controller and policy task one gait table and a slewed command."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.control.support_height import SupportHeight
from src.learning.baselines import baseline_policy, make_baseline, policy_env
from src.learning.env import LocomotionEnv
from src.learning.rollout import run_episode
from src.paths import CONFIGS
from src.walking import method_config
from src.reference.schedule import SpeedSchedule

METHODS = {
    "pdpi": ("alip-pdpi", "feedback_config"),
    "mpc": ("alip-mpc", "feedback_config"),
    "alip-straight": ("alip-fb", "tracking_config"),
    "fourier-straight": ("fourier-lip", "tracking_config"),
}


def load(name):
    return json.loads((CONFIGS / f"training/{name}.json").read_text())


def scheduled(method, speed, schedule=None, feedback=None, **kwargs):
    gait, key = METHODS[method]
    spec = method_config(gait, "demo")
    control = spec["control"]
    control["speed_schedule"].update(schedule or {})
    return make_baseline(method, desired_velocity=[speed, 0.], control_config=control,
                         seed=101, **{key: {**spec["feedback"], **(feedback or {})}}, **kwargs)


def test_schedule_interpolates_every_field_and_rejects_extrapolation():
    config = method_config("alip-pdpi", "demo")["control"]["speed_schedule"]
    original = deepcopy(config)
    schedule = SpeedSchedule(config, ("swing_yaw_scale",))
    low, high = config["anchors"][:2]
    assert schedule.at(low["speed_m_s"]) == {k: v for k, v in low.items() if k != "speed_m_s"}
    middle = schedule.at(.5 * (low["speed_m_s"] + high["speed_m_s"]))
    for key, value in middle.items():
        assert value == pytest.approx(.5 * (low[key] + high[key]))
    assert config == original
    for speed in (low["speed_m_s"] - .01, config["anchors"][-1]["speed_m_s"] + .01, float("nan")):
        with pytest.raises(ValueError, match="Command must lie"):
            schedule.at(speed)
    with pytest.raises(ValueError, match="increasing speeds"):
        SpeedSchedule({**config, "anchors": config["anchors"][::-1]}, ("swing_yaw_scale",))
    with pytest.raises(ValueError, match="Each speed anchor requires"):
        SpeedSchedule(config)
    with pytest.raises(ValueError, match="speed-schedule-v1"):
        SpeedSchedule({**config, "version": "support-v1"}, ("swing_yaw_scale",))
    with pytest.raises(ValueError, match="standing-start limit"):
        SpeedSchedule({**config, "acceleration_m_s2": 0.}, ("swing_yaw_scale",))


@pytest.mark.parametrize("method", METHODS)
def test_scheduled_command_slews_from_the_standing_start_limit_and_resets(method):
    env = scheduled(method, 3., dict(settle_s=.02, acceleration_m_s2=40.), max_steps=4)
    limit = env.schedule.standing_start_limit
    assert env.effective_configuration()["start_command_m_s"] == limit
    for _ in range(2):
        state = env.reset()
        assert env.desired_velocity[0] == limit and state[54] == limit
        assert env.point == env.schedule.at(limit)
        result = run_episode(env, baseline_policy(env))
        assert result["applied_command_m_s"] == result["command_target_m_s"] == 3.
        assert result["full_command_seconds"] == pytest.approx(.04)
        limits = dict(zip(env.physics.motor_names, env.physics.motor_speed_limits))
        assert all(speed <= limits[name]
                   for name, speed in result["peak_motor_speed_rad_s"].items())


@pytest.mark.parametrize("method", METHODS)
def test_schedule_sets_the_gait_and_feedforward_at_the_first_support(method):
    env = scheduled(method, 1., max_steps=1)
    env.reset()
    point = env.schedule.at(1.)
    assert env.step_period == point["step_period_s"]
    if env.reference == "fourier":
        assert env.gait.duration == point["step_period_s"]
        assert env.gait.balance.height == point["com_height_m"]
        assert env.gait.balance.step_reach_m == point["step_reach_m"]
        assert env.gait.tracking.feedforward_m_s == point["speed_feedforward_m_s"]
        return
    controller = env.gait.controller
    assert controller.step_period == point["step_period_s"]
    assert controller.walking_height == point["com_height_m"]
    assert controller.foot_clearance == point["foot_clearance_m"]
    assert controller.swing_toe_differential_rad == point["swing_toe_differential_rad"]
    if method == "alip-straight":
        assert env.gait.tracking.feedforward_m_s == point["speed_feedforward_m_s"]
    else:
        assert env.speed_feedforward == point["speed_feedforward_m_s"]
        assert env.swing_yaw_scale == point["swing_yaw_scale"]


def test_alip_start_height_blends_from_standing_then_returns_to_schedule():
    """Check measured support height, midpoint and return to the steady reference."""
    env = scheduled("pdpi", 2., max_steps=26)
    state = env.reset()
    data = env.physics.d
    standing = data.subtree_com[0, 2] - data.joint("left-toe-pitch").xanchor[2]
    target = env.point["com_height_m"]
    policy = baseline_policy(env)
    for _ in range(13):
        state, _, _ = env.step(policy(state))
    t = data.time - env.physics.m.opt.timestep
    u = t / env.schedule.height_transition_s
    expected = standing + (target - standing) * u * u * (3 - 2 * u)
    assert env.gait.controller.walking_height == pytest.approx(expected)
    for _ in range(12):
        state, _, _ = env.step(policy(state))
    assert env.gait.controller.walking_height == target


def test_command_plan_retargets_in_both_directions_and_restarts_the_hold():
    env = scheduled("pdpi", 2., dict(settle_s=.02, acceleration_m_s2=40.),
                    command_plan=[(.04, 1.5), (.1, 2.25)], max_steps=8)
    policy = baseline_policy(env)
    state, applied = env.reset(), []
    for _ in range(8):
        state, _, _ = env.step(policy(state))
        applied.append(env.last_info["applied_command_m_s"])
    assert applied[:3] == [2., 2., 2.]
    assert min(applied) == 1.5 and applied[-1] == 2.25
    assert np.max(abs(np.diff(applied))) <= 40. * env.control_dt + 1e-12
    assert env.last_info["command_target_m_s"] == 2.25
    assert env.last_info["full_command_seconds"] == pytest.approx(.04)
    with pytest.raises(ValueError, match="Command must lie"):
        env.set_command(3.5)
    with pytest.raises(ValueError, match="Command must lie"):
        scheduled("pdpi", 2., command_plan=[(1., .5)], max_steps=1)
    with pytest.raises(ValueError, match="requires a speed schedule"):
        make_baseline("pdpi", command_plan=[(1., 1.)], max_steps=1)
    with pytest.raises(ValueError, match="Unsupported control configuration keys"):
        make_baseline("pdpi", control_config={"pdpi_landing": {}}, max_steps=1)


def test_slewed_command_arrives_on_the_scheduled_step():
    env = scheduled("pdpi", 2.5, max_steps=426)
    policy = baseline_policy(env)
    state = env.reset()
    for _ in range(426):
        state, _, _ = env.step(policy(state))
    assert env.last_info["applied_command_m_s"] == 2.5
    assert env.last_info["full_command_seconds"] == pytest.approx(.02)


def test_schedule_is_the_only_source_of_its_gait_and_feedforward():
    control = method_config("alip-fb", "demo")["control"]
    control["walking_parameters"]["zH_"] = .9
    with pytest.raises(ValueError, match="A speed schedule owns"):
        make_baseline("alip-straight", desired_velocity=[2., 0.], control_config=control,
                      tracking_config=method_config("alip-fb", "demo")["feedback"], max_steps=1)
    with pytest.raises(ValueError, match="owns the forward feedforward"):
        scheduled("alip-straight", 2., feedback=dict(speed_gain=1.2), max_steps=1)
    with pytest.raises(ValueError, match="owns the forward feedforward"):
        scheduled("mpc", 2., feedback=dict(speed_feedforward_m_s=.5), max_steps=1)


def policy_task(speed, **kwargs):
    control = load("policy-schedule")
    control["speed_schedule"].update(settle_s=.02, acceleration_m_s2=40.)
    return dict(reference="alip", task_mode="velocity", reward_version="speed-yaw-v1",
                action_limit=1., desired_velocity=[speed, 0.], control_config=control,
                seed=101, **kwargs)


def test_policy_task_walks_the_scheduled_gait_with_two_normalized_corrections():
    task = policy_task(3., max_steps=4)
    saved = deepcopy(task)
    env = policy_env(**task)
    assert task == saved
    assert (env.observation_dim, env.action_dim) == (64, 2)
    limit = env.schedule.standing_start_limit
    assert env.reset()[54] == limit and env.point == env.schedule.at(limit)
    assert (env.whole_body_yaw.damping, env.whole_body_yaw.limit) == (32., 45.)
    result = run_episode(env, lambda state: np.array([.5, -.5]))
    assert result["applied_command_m_s"] == result["command_target_m_s"] == 3.
    assert result["full_command_seconds"] == pytest.approx(.04)
    assert result["joint_residual_radians"] == pytest.approx([.02, -.02])
    assert result["forward_command_correction_m_s"] == pytest.approx(-.4)
    assert env.effective_configuration()["speed_schedule"] == task["control_config"][
        "speed_schedule"
    ]


def test_policy_task_selects_the_schedule_and_rejects_other_contracts():
    assert type(policy_env(reference="alip", max_steps=1)) is LocomotionEnv
    with pytest.raises(ValueError, match="requires a speed schedule"):
        policy_env(reference="alip", max_steps=1, command_plan=[[1., 2.]])
    with pytest.raises(ValueError, match="symmetric speed reward"):
        policy_env(**{**policy_task(2., max_steps=1), "reward_version": "speed-v1"})
    with pytest.raises(ValueError, match="Command must lie"):
        policy_env(**policy_task(2., max_steps=1, command_plan=[[1., 3.5]]))
    task = policy_task(2., max_steps=1)
    del task["control_config"]["whole_body_yaw"]
    with pytest.raises(ValueError, match="requires the stance yaw moment"):
        policy_env(**task)


@pytest.mark.parametrize("method", METHODS)
def test_classical_yaw_schedule_respects_capture_and_restores_the_current_anchor(method):
    """Keep the low-speed stance gain separate from recovery gains and higher speeds."""
    parent = method_config(METHODS[method][0], "demo")["control"]
    anchors = parent["speed_schedule"]["anchors"]
    yaw = parent["whole_body_yaw"]
    for row in anchors:
        row.update(yaw_damping_nm_s_per_rad=yaw["kd_nm_s_per_rad"], yaw_limit_nm=yaw["limit_nm"])
    anchors[0].update(yaw_damping_nm_s_per_rad=55., yaw_limit_nm=75.)
    env = scheduled(method, 1., dict(anchors=anchors))
    state = env.reset()
    env.step(baseline_policy(env)(state))
    moment = env.whole_body_yaw
    assert (moment.damping, moment.limit) == (55., 75.)
    if method == "pdpi":
        env.recovery.active = True
        env._set_capture(True)
        env._apply_gait(1.25)
        assert (moment.damping, moment.limit) == (70., 80.)
        env.recovery.active = False
        env._set_capture(False)
        assert (moment.damping, moment.limit) == (43.5, 60.)
    env._apply_gait(2.)
    assert (moment.damping, moment.limit) == (yaw["kd_nm_s_per_rad"], yaw["limit_nm"])
    state = env.reset()
    env.step(baseline_policy(env)(state))
    assert (moment.damping, moment.limit) == (55., 75.)
    del anchors[-1]["yaw_limit_nm"]
    with pytest.raises(ValueError, match="Each speed anchor"):
        scheduled(method, 1., dict(anchors=anchors))


def test_fourier_minimum_step_width_respects_the_recovery_cap():
    """Interpolate the minimum separation and restore the old bound at high speed."""
    anchors = method_config("fourier-lip", "demo")["control"]["speed_schedule"]["anchors"]
    for point in anchors:
        point["min_step_width_m"] = .1
    anchors[0]["min_step_width_m"] = .14
    env = scheduled("fourier-straight", 1., dict(anchors=anchors))
    env.reset()
    assert env.gait.balance.min_step_width_m == .14
    env._apply_gait(1.25)
    assert env.gait.balance.min_step_width_m == pytest.approx(.12)
    env._apply_gait(1.5)
    assert env.gait.balance.min_step_width_m == .1
    for width in (.09, .41):
        anchors[0]["min_step_width_m"] = width
        with pytest.raises(ValueError, match="Minimum step width"):
            scheduled("fourier-straight", 1., dict(anchors=anchors))


def test_fourier_arc_interpolation_and_reach():
    """Disable each optional arc at untouched anchors and reject inward motion."""
    anchors = method_config("fourier-lip", "demo")["control"]["speed_schedule"]["anchors"]
    for point in anchors:
        point.update(lift_arc_m=0., landing_arc_m=0.)
    anchors[0].update(lift_arc_m=.004, landing_arc_m=.008)
    env = scheduled("fourier-straight", 1., dict(anchors=anchors))
    env.reset()
    balance = env.gait.balance
    assert (balance.lift_arc_m, balance.landing_arc_m) == (.004, .008)
    env._apply_gait(1.5)
    assert (balance.lift_arc_m, balance.landing_arc_m) == (0., 0.)
    for invalid in (-.01, 2.):
        anchors[0]["lift_arc_m"] = invalid
        with pytest.raises(ValueError, match="Outward swing arc"):
            scheduled("fourier-straight", 1., dict(anchors=anchors))


def test_fourier_stance_toe_damping_only_removes_energy_from_the_support_side():
    """Dissipation must leave swing PD and the original high-speed torques unchanged."""
    anchors = method_config("fourier-lip", "demo")["control"]["speed_schedule"]["anchors"]
    for point in anchors:
        point["stance_toe_damping_nm_s_per_rad"] = 0.
    anchors[0]["stance_toe_damping_nm_s_per_rad"] = 3.
    env = scheduled("fourier-straight", 1., dict(anchors=anchors))
    env.reset()
    q = np.zeros(12)
    dq = np.array([0., 0., 0., 0., 5., -6.] * 2)
    for side, base in [(-1, 4), (1, 10)]:
        env._apply_gait(1.)
        low, _ = env.pd.update(q, dq, q, q, side)
        env._apply_gait(1.25)
        half, _ = env.pd.update(q, dq, q, q, side)
        assert half[base:base + 2].tolist() == [-7.5, 9.]
        env._apply_gait(1.5)
        high, _ = env.pd.update(q, dq, q, q, side)
        assert high[base:base + 2].tolist() == [0., 0.]
        high[base:base + 2] = [-15., 18.]
        np.testing.assert_array_equal(low, high)
    anchors[0]["stance_toe_damping_nm_s_per_rad"] = -1.
    with pytest.raises(ValueError, match="physical gait values"):
        scheduled("fourier-straight", 1., dict(anchors=anchors))


def test_policy_schedule_sets_the_yaw_moment_damping_and_bound_by_command():
    env = policy_env(**policy_task(3., max_steps=30))
    env.reset()
    gains, done = [], False
    while not done:
        done = env.step(np.zeros(2))[2]
        gains.append((env.whole_body_yaw.damping, env.whole_body_yaw.limit))
    # The gait changes at the first support exchange after the command reaches 3.0 m/s.
    assert gains[0] == (32., 45.) and gains[-1] == (70., 80.)
    assert env.point == env.schedule.at(3.)
    # The hip-yaw correction closes at 3.0 m/s; the forward correction keeps its range.
    assert env.yaw_action_scale == 0.
    assert env._yaw_residual(np.array([1., -1., 0.]), 1).tolist() == [0., 0.]
    task = policy_task(2., max_steps=2)
    for anchor in task["control_config"]["speed_schedule"]["anchors"]:
        del anchor["yaw_action_scale"]
    env = policy_env(**task)
    env.reset()
    assert env.yaw_action_scale == 1. and "yaw_action_scale" not in env.point
    with pytest.raises(ValueError, match="nonnegative yaw damping"):
        env.whole_body_yaw.set_gains(10., 0.)


def test_training_saves_the_schedule_and_evaluation_retargets_the_command(tmp_path):
    from src.commands.train import main

    assert main(argv=[
        "--algorithm", "ppo", "--reward-version", "speed-yaw-v1", "--action-limit", "1",
        "--pd-config", str(CONFIGS / "training/policy-schedule.json"),
        "--desired-velocity", "2.0", "0", "--max-steps", "3", "--total-steps", "4",
        "--rollout-steps", "2", "--batch-size", "2", "--save-every", "1",
        "--output", str(tmp_path / "train"),
    ]) == 0
    saved = json.loads((tmp_path / "train/config.json").read_text())["task"]["control_config"]
    assert saved == load("policy-schedule")
    assert main(evaluate=True, argv=[
        "--checkpoint", str(tmp_path / "train/checkpoint.pt"), "--episodes", "1",
        "--max-steps", "3", "--desired-velocity", "1.5", "0", "--command-plan", "0.02:1.25",
        "--output", str(tmp_path / "evaluate"),
    ]) == 0
    episode = json.loads((tmp_path / "evaluate/report.json").read_text())["episodes"][0]
    # The applied command holds its start value until the settle time.
    assert (episode["command_target_m_s"], episode["applied_command_m_s"]) == (1.25, 1.5)


def test_applied_residual_and_work_share_the_hold_boundary():
    task = policy_task(3., max_steps=3)
    task["control_config"]["speed_schedule"]["standing_start_limit_m_s"] = 3.
    env = policy_env(**task)
    env.reset()
    env.step(np.array([1., 1.]))
    before = env.physics.positive_work_j
    env.step(np.array([1., 1.]))
    info = env.last_info
    assert info["forward_command_correction_m_s"] == .8
    assert info["issued_hip_yaw_offset_rad"] == [0., 0.]
    assert info["issued_forward_residual_m_s"] == pytest.approx(.14)
    assert info["combined_forward_offset_m_s"] == .8
    assert info["full_command_seconds"] == pytest.approx(.02)
    assert info["full_command_positive_work_j"] == pytest.approx(env.physics.positive_work_j - before)
    assert 0 <= info["applied_torque_limit_fraction"] <= 1
    assert env.decision_peak_tilt >= info["tilt"] - 1e-10
    assert env.decision_peak_lateral >= abs(info["lateral_offset"]) - 1e-10


@pytest.mark.parametrize("method", ["pdpi", "mpc"])
def test_combined_pi_stops_integrating_at_the_shared_limit(method):
    from src.control.speed import HeadingSpeedFeedback

    spec = method_config(METHODS[method][0], "demo")
    config = spec["feedback"]
    feedback = HeadingSpeedFeedback(config, .02)
    legacy = HeadingSpeedFeedback(config, .02)
    ff = spec["control"]["speed_schedule"]["anchors"][-1]["speed_feedforward_m_s"]
    x = np.zeros(64)
    x[54], x[63], x[47] = 3., 1., -1.
    for _ in range(100):
        feedback(x, scheduled_offset=ff)
        legacy(x)
    assert feedback.integral == 0 and legacy.integral > 0
    x[47] = .2
    assert ff + .8 * feedback(x, scheduled_offset=ff)[2] < .8
    assert ff + .8 * legacy(x)[2] > .8
    x[47] = 6.
    old = feedback.integral
    feedback(x, scheduled_offset=ff)
    assert feedback.integral == old
    env = scheduled(method, 3., feedback=dict(antiwindup="combined-v2"), max_steps=1)
    assert env.effective_configuration()["antiwindup"] == "combined-v2"


def test_scheduled_hip_knee_actions_reach_only_the_four_original_targets():
    task = policy_task(2., max_steps=5)
    nominal = policy_env(**task)
    joint = policy_env(**task, action_layout="hip-knee-v1")
    base_state, joint_state = nominal.reset(), joint.reset()
    assert (len(base_state), len(joint_state), joint.action_dim) == (64, 65, 4)
    for _ in range(2):
        nominal.step(np.zeros(2))
        state, _, _ = joint.step(np.zeros(4))
        np.testing.assert_array_equal(nominal.physics.d.qpos, joint.physics.d.qpos)
        np.testing.assert_array_equal(nominal.physics.d.qvel, joint.physics.d.qvel)
        np.testing.assert_array_equal(state[56:60], np.zeros(4))

    expected = np.array([.2, -.4, .7, -.9])
    targets = []
    for env in (nominal, joint):
        track = env._tracking_torque

        def capture(q, dq, qd, dqd, stance, track=track):
            targets.append(qd.copy())
            return track(q, dq, qd, dqd, stance)

        env._tracking_torque = capture
    nominal.step(np.zeros(2))
    state, _, _ = joint.step(expected)
    change = np.zeros_like(targets[0])
    change[[2, 3, 8, 9]] = .04 * expected
    np.testing.assert_allclose(targets[joint.action_repeat] - targets[0], change, atol=1e-14)
    np.testing.assert_array_equal(state[56:60], expected)
    assert joint.last_info["issued_forward_residual_m_s"] == 0.
    assert joint.effective_configuration()["action_layout"] == "hip-knee-v1"


@pytest.mark.parametrize("method", ["pdpi", "fourier-straight"])
def test_lateral_recovery_responds_to_force_and_clears_on_reset(method):
    """A measured lateral impulse switches placement only for the disturbed episode."""
    env = scheduled(method, 2., max_steps=8)
    state = env.reset()
    policy = baseline_policy(env)
    state, _, _ = env.step(policy(state))
    assert not env.recovery.active
    env.physics.d.body("base").xfrc_applied[1] = 100.
    env.step(policy(state))
    assert env.recovery.active
    if method == "pdpi":
        assert env.gait.controller.capture_min_width_m == env.recovery.config["min_width_m"]
        assert env.whole_body_yaw.limit == env.recovery.config["yaw_limit_nm"]
    else:
        assert env.gait.balance.capture_max_width_m == env.recovery.config["max_width_m"]
    env.reset()
    assert not env.recovery.active
    if method == "pdpi":
        assert env.gait.controller.capture_min_width_m == 0.
        assert env.whole_body_yaw.limit == env.whole_body_yaw.config["limit_nm"]
    else:
        assert env.gait.balance.capture_max_width_m == 0.


def test_recovery_roll_only_acts_on_loaded_toes_and_respects_caps():
    """Pair toe efforts on the loaded leg and respect individual effort limits."""
    recovery = scheduled("pdpi", 2.).recovery
    names = ["left-toe-A", "left-toe-B", "right-toe-A", "right-toe-B"]
    torque = np.zeros(4)
    recovery.delta_v_m_s = .2
    recovery.apply_roll(torque, names, np.array([3., 8., 8., 8.]),
                        {"left_load_n": 100., "right_load_n": 0.})
    assert np.array_equal(torque, [-3., -4., 0., 0.])


def test_policy_recovery_limits_only_the_interrupted_swing():
    """The width cap expires at support transfer while yaw damping persists until timeout."""
    env = policy_env(**policy_task(2., max_steps=240))
    env.reset()
    # Start after the forward speed ramp, with the left swing foot trailing.
    for _ in range(105):
        env.step(np.zeros(2))
    assert env.stance == 1
    feet = env.physics.d
    assert feet.body("left-foot").xpos[0] < feet.body("right-foot").xpos[0]
    env.physics.d.body("base").xfrc_applied[1] = 100.
    env.step(np.zeros(2))
    env.physics.d.body("base").xfrc_applied[1] = 0.
    controller = env.gait.controller
    assert controller.capture_max_width_m == env.recovery.config["first_max_width_m"]
    for _ in range(11):
        env.step(np.zeros(2))
    assert controller.capture_max_width_m == .6
    assert env.whole_body_yaw.limit == env.recovery.config["yaw_limit_nm"]
    for _ in range(112):
        env.step(np.zeros(2))
    assert not env.recovery.active
    assert env.whole_body_yaw.limit == env.point["yaw_limit_nm"]
    assert controller.capture_min_width_m == 0.


def test_stance_side_roll_preserves_width_and_restores_yaw():
    """Apply the separate stance-side gain without capping the uninvolved swing."""
    task = policy_task(2., max_steps=240)
    config = task["control_config"]["speed_schedule"]["lateral_recovery"]
    config["stance_toe_gain_nm_s_per_m"] = 90.
    env = policy_env(**task)
    env.reset()
    for _ in range(105):
        env.step(np.zeros(2))
    assert env.stance == 1
    force = env.physics.d.body("base").xfrc_applied
    force[1] = -100.
    env.step(np.zeros(2))
    force[1] = 0.
    assert env.recovery.stance_roll and env.recovery.assist_roll
    assert not env.recovery.limit_swing
    assert env.gait.controller.capture_max_width_m == .6
    torque = np.zeros(2)
    env.recovery.apply_roll(torque, ["right-toe-A", "right-toe-B"], np.full(2, 30.),
                            {"left_load_n": 0., "right_load_n": 1000.})
    np.testing.assert_allclose(torque, -90. * env.recovery.delta_v_m_s)
    for _ in range(12):
        env.step(np.zeros(2))
    assert env.whole_body_yaw.damping == config["yaw_damping_nm_s_per_rad"]
    env.reset()
    assert not env.recovery.stance_roll
    assert env.whole_body_yaw.limit == env.point["yaw_limit_nm"]


def test_mpc_recovery_brakes_outward_yaw_without_changing_placement():
    """A lateral impulse enables preview damping while leaving MPC placement unmodified."""
    env = scheduled("mpc", 2., max_steps=5)
    state = env.reset()
    policy = baseline_policy(env)
    state, _, _ = env.step(policy(state))
    yaw = env.whole_body_yaw
    assert yaw.braking is None
    env.physics.d.body("base").xfrc_applied[1] = 100.
    env.step(policy(state))
    assert yaw.braking == env.recovery.config
    assert env.gait.controller.capture_min_width_m == 0.
    names = env.speed_envelope.names
    caps = env.speed_envelope.torque_limits
    for rate, expected in ((1., -80.), (-1., 1.2)):
        yaw.update(env.physics.d, np.zeros(len(names)), names, caps, .11, rate)
        assert yaw.last["requested_moment_nm"] == pytest.approx(expected)
    env.reset()
    assert yaw.braking is None


def test_combined_action_matches_zero_and_preserves_joint_and_yaw_channels():
    """Check six-channel history, exact zero behavior and concurrent physical offsets."""
    task = policy_task(2., max_steps=5)
    base = policy_env(**task)
    joint = policy_env(**task, action_layout="combined-v1")
    base.reset()
    assert joint.reset().shape == (67,)
    normal, _, _ = base.step(np.zeros(2))
    state, _, _ = joint.step(np.zeros(6))
    np.testing.assert_array_equal(joint.physics.d.qpos, base.physics.d.qpos)
    np.testing.assert_array_equal(joint.physics.d.qvel, base.physics.d.qvel)
    np.testing.assert_array_equal(state[62:], normal[59:])
    action = np.array([.1, -.05, .2, -.4, .7, -.9])
    targets = []
    for env in (base, joint):
        track = env._tracking_torque

        def capture(q, dq, qd, dqd, stance, track=track):
            """Measure the requested joint angles before torque tracking."""
            targets.append(qd.copy())
            return track(q, dq, qd, dqd, stance)

        env._tracking_torque = capture
    base.step(action[:2])
    state, _, _ = joint.step(action)
    delta = np.zeros_like(targets[0])
    delta[[2, 3, 8, 9]] = .04 * action[2:]
    np.testing.assert_allclose(targets[joint.action_repeat] - targets[0], delta, atol=1e-14)
    np.testing.assert_array_equal(state[56:62], action)
    for key in ("issued_hip_yaw_offset_rad", "issued_forward_residual_m_s"):
        assert joint.last_info[key] == pytest.approx(base.last_info[key])
    np.testing.assert_array_equal(joint.reset()[56:62], np.zeros(6))


@pytest.mark.parametrize("scene", ["push", "rough"])
def test_training_exposure_on_combined_zero_policy(scene):
    """Measure consecutive pulses or loaded course entry and exit under actual dynamics."""
    from src.learning.curriculum import block_task
    from src.learning.perturbations import TrainingPulses

    config = load("robustness")
    config["blocks"] = [dict(stage="recovery", repeat=1, scenes=[scene])]
    config["course"] = json.loads((CONFIGS / config["course"]).read_text())
    task = policy_task(2., max_steps=1250, action_layout="combined-v1")
    task["control_config"] = load("policy-schedule")
    task, _, pushes = block_task(task, config, [])
    env = policy_env(**task)
    env.reset()
    steps = TrainingPulses(env, pushes) if pushes else env
    while not env.termination:
        if steps.step(np.zeros(6))[2]:
            break
        if env.course_exit_s is not None:
            break
    if pushes:
        rows = steps.report()
        assert [r["status"] for r in rows] == ["delivered"] * 3
        for row, sign in zip(rows, [1, -1, 1]):
            assert 0 <= row["start_s"] - row["after_s"] <= 1
            np.testing.assert_allclose(row["impulse_world_ns"], [0., 5 * sign, 0.])
    else:
        assert env.course_exit_s is not None
        assert {side for zone, side in env.course_contacts} == {0, 1}
        assert all(c["force"] > 1 for c in env.course_contacts.values())


def test_capture_push_is_causal_and_resets_height_rate():
    """Backward impulses lower the target smoothly and reset restores the original task."""
    task = policy_task(2., max_steps=380)
    task["control_config"]["push_response"] = "capture"
    env = policy_env(**task)
    env.reset()
    controller = env.gait.controller
    for _ in range(105):
        env.step(np.zeros(2))
    assert env.last_drop_m < 1e-10 and controller.height_rate_m_s == pytest.approx(0.)
    env.physics.d.body("base").xfrc_applied[0] = -100.
    env.step(np.zeros(2))
    assert 0 < env.last_drop_m < .02 and controller.height_rate_m_s < 0
    assert 0 < env.support_height.forward_relief_m_s < .20
    env.physics.d.body("base").xfrc_applied[0] = 0.
    env.reset()
    assert env.last_drop_m == 0. and env.gait.controller.height_rate_m_s == 0.
    with pytest.raises(ValueError):
        env.gait.controller.height_rate_m_s = float("nan")


@pytest.mark.parametrize("mode", [
    "height", "placement", "combined", "coupled", "capture-steer", "capture-pulse",
    "capture-adaptive",
])
def test_unsupported_push_response_is_rejected(mode):
    """Retired controls cannot silently fall back to the current controller."""
    task = policy_task(2., max_steps=8)
    task["control_config"]["push_response"] = mode
    with pytest.raises(ValueError, match="push_response"):
        policy_env(**task)



def test_diagonal_damping_and_repeat_duration():
    """Separate backward overlap from a pure lateral repeat and stop extra placement."""
    task = policy_task(2., max_steps=240)
    task["control_config"]["push_response"] = "capture-yaw"
    env = policy_env(**task)
    for backward in (True, False):
        env.reset()
        for _ in range(105):
            env.step(np.zeros(2))
        force = env.physics.d.body("base").xfrc_applied
        force[:2] = [-71., -71.] if backward else [0., -100.]
        for _ in range(5):
            env.step(np.zeros(2))
        gains = env.recovery.config if backward else env.point
        assert env.whole_body_yaw.damping == gains["yaw_damping_nm_s_per_rad"]
        force[:2] = 0.
        if backward:
            continue
        for _ in range(7):
            env.step(np.zeros(2))
        force[1] = -100.
        env.step(np.zeros(2))
        force[1] = 0.
        assert env.recovery.repeated
        for _ in range(13):
            env.step(np.zeros(2))
        assert env.recovery.repeated


def capture_task(mode, trigger_m_s2):
    """Select a push response and an explicit lateral trigger in m/s2."""
    task = policy_task(2., max_steps=1)
    control = task["control_config"]
    control["push_response"] = mode
    control["speed_schedule"]["lateral_recovery"]["trigger_m_s2"] = trigger_m_s2
    return task


def feed(detector, accelerations, *stance):
    """Return detector outputs for fabricated velocity differences without ground force."""
    detector.reset()
    dt = detector.model.opt.timestep
    data = SimpleNamespace(time=0., subtree_linvel=np.zeros((1, 3)), qfrc_constraint=np.zeros(2),
                           body=lambda name: SimpleNamespace(xpos=np.zeros(3)))
    outputs = [detector.update(data, .24, *stance)]
    for acceleration in accelerations:
        data.time += dt
        data.subtree_linvel += acceleration * dt
        outputs.append(detector.update(data, .24, *stance))
    return outputs


@pytest.mark.parametrize("mode", ["capture", "capture-yaw", "capture-landing", "capture-xy"])
def test_only_capture_xy_shares_the_lateral_trigger(mode, monkeypatch):
    """A 0.738 m/s2 change crosses 1/sqrt(2) laterally, and backward only when shared."""
    env = policy_env(**capture_task(mode, 2 ** -.5))
    shared = mode == "capture-xy"
    monkeypatch.setattr("mujoco.mj_subtreeVel", lambda model, data: None)
    for size, lateral, backward in ((.70, False, False), (.738, True, shared), (1.1, True, True)):
        feed(env.recovery, [-size], 1)
        feed(env.support_height, [-size])
        assert env.recovery.active == lateral
        assert (env.support_height.request_m > 0) == backward


def test_capture_xy_preserves_existing_backward_detection(monkeypatch):
    """Capture-yaw ignores the lateral trigger, and capture-xy equals it at 1 m/s2."""
    cases = [("capture-yaw", 1.), ("capture-yaw", 2 ** -.5), ("capture-xy", 1.)]
    envs = [policy_env(**capture_task(*case)) for case in cases]
    monkeypatch.setattr("mujoco.mj_subtreeVel", lambda model, data: None)
    sequence = [-.738, -1.1, -20., 1.1, 0.] * 50
    expected, *others = [feed(env.support_height, sequence) for env in envs]
    assert max(expected) > 0
    assert all(values == expected for values in others)
    assert all(env.diagonal_damping and not env.landing_assist for env in envs)


@pytest.mark.parametrize("trigger", [0., -1., float("nan"), float("inf"), True, "1"])
def test_shared_trigger_rejects_invalid_values(trigger):
    """The public constructor and the scheduled task both refuse a nonphysical threshold."""
    with pytest.raises(ValueError, match="positive finite"):
        SupportHeight(None, trigger)
    with pytest.raises(ValueError):
        policy_env(**capture_task("capture-xy", trigger))


@pytest.mark.parametrize("direction", [-1., 1.])
def test_landing_assist_changes_only_aligned_repeats(direction):
    """A second aligned push adds pressure and damping without changing swing limits."""
    task = policy_task(2., max_steps=240)
    task["control_config"]["push_response"] = "capture-landing"
    env = policy_env(**task)
    env.reset()
    for _ in range(105):
        env.step(np.zeros(2))
    force = env.physics.d.body("base").xfrc_applied
    force[1] = -100.
    for _ in range(5):
        env.step(np.zeros(2))
        assert not env.recovery.assist_roll
    force[1] = 0.
    for _ in range(7):
        env.step(np.zeros(2))
    force[1] = direction * 100.
    env.step(np.zeros(2))
    force[1] = 0.
    assert env.recovery.assist_roll == (direction < 0)
    assert env.landing_damping == (direction < 0)
    assert env.gait.controller.capture_max_width_m == .6
    gains = env.recovery.config if direction < 0 else env.point
    assert env.whole_body_yaw.damping == gains["yaw_damping_nm_s_per_rad"]
    env.reset()
    assert not env.landing_damping and not env.recovery.assist_roll
