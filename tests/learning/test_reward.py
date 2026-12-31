"""Heading-speed and RMSE rewards and the RMSE measurement windows."""

import numpy as np
import pytest

from src.learning.env import LocomotionEnv
from src.learning.rollout import EpisodeMetrics


def test_heading_peak_covers_every_scored_physics_step_and_resets():
    env = LocomotionEnv(task_mode="velocity", desired_velocity=[2., 0.], seed=93,
                        max_steps=32, action_limit=1, reward_version="speed-yaw-v1")
    env.reset()
    recorded = [abs(env._heading_error())]
    step = env.physics.step

    def record(torque, names):
        step(torque, names)
        recorded.append(abs(env._heading_error()))

    env.physics.step = record
    for i in range(32):
        _, _, done = env.step(np.array([.3 * np.sin(i), .75]))
        assert env.last_info["max_physics_heading_rad"] == max(recorded)
        if done:
            break
    assert len(recorded) == env.physics_steps + 1
    env.reset()
    assert env.max_physics_heading_rad == abs(env._heading_error())


def test_filtered_ramp_matches_numerical_filter_and_preserves_endpoint():
    from src.learning.env import _filtered_speed_target

    for speed in (2., 2.25, 2.5):
        filtered = 0.
        dt, tau = 1e-4, .44
        for i in range(30000):
            t = (i + .5) * dt
            command = speed * min(t / 2., 1.)
            filtered += -np.expm1(-dt / tau) * (command - filtered)
        assert _filtered_speed_target(speed, 3., tau) == pytest.approx(filtered, abs=1e-7)
        assert _filtered_speed_target(speed, 0., tau) == 0.
        assert _filtered_speed_target(speed, 30., tau) == pytest.approx(speed)


def test_startup_reward_uses_ramped_targets():
    from src.learning.env import _filtered_speed_target

    task = dict(task_mode="velocity", desired_velocity=[2., 0.], seed=93,
                max_steps=12, action_limit=1)
    new = LocomotionEnv(reward_version="speed-yaw-v1", **task)
    new.reset()
    for _ in range(12):
        new.step(np.array([.1, .75]))
        info = new.last_info
        target = _filtered_speed_target(
            2., info["simulation_time"], 2 * new.gait.controller.step_period
        )
        expected = -32 * info["elapsed_step_seconds"] * (info["filtered_velocity"][0]-target)**2
        components = info["reward_components"]
        assert components["filtered_forward_velocity"] == pytest.approx(expected)
        dt = info["elapsed_step_seconds"]
        heading = info["heading_error"]
        prediction = heading + .25 * info["heading_rate_radians_per_second"]
        prediction = np.arctan2(np.sin(prediction), np.cos(prediction))
        assert components["heading_error"] == pytest.approx(-8 * dt * heading**2)
        assert components["predicted_heading_error"] == pytest.approx(-2 * dt * prediction**2)


def test_yaw_rate_cost_integrates_physics_rate():
    import mujoco
    from src import robot

    task = dict(task_mode="velocity", desired_velocity=[2.5, 0.], seed=93,
                max_steps=18, action_limit=1)
    new = LocomotionEnv(reward_version="speed-yaw-v1", **task)
    new.reset()
    step = new.physics.step
    integral = 0.0

    def inspect(*args):
        nonlocal integral
        # Independently differentiate the orientation using MuJoCo's quaternion integrator.
        quat = new.physics.d.qpos[3:7].copy()
        before = robot.quaternion_to_euler(*quat)[2]
        mujoco.mju_quatIntegrate(quat, new.physics.d.qvel[3:6], 1e-7)
        delta = robot.quaternion_to_euler(*quat)[2] - before
        rate = np.arctan2(np.sin(delta), np.cos(delta)) / 1e-7
        integral += rate**2 * new.physics.m.opt.timestep
        return step(*args)

    new.physics.step = inspect
    for action in np.random.default_rng(93).uniform(-.3, .3, (18, 2)):
        integral = 0.0
        new.step(action)
        assert new.last_info["yaw_rate_squared_integral_rad2_per_s"] == pytest.approx(
            integral, rel=2e-6, abs=1e-10
        )
        assert new.last_info["reward_components"]["yaw_rate"] == pytest.approx(
            -2 * integral, rel=2e-6, abs=1e-10
        )
    assert new.truncated and not new.last_info["terminated"]


def test_windows_partition_weighted_errors_and_complete_cycles():
    metrics = EpisodeMetrics([2., 0.], 1.)
    # Steps cross both window boundaries; time is scored duration, not simulation time.
    errors = [[-2., .3], [-1., .2], [.5, .1]]
    durations = [1.5, 2., 3.]
    cycle_speeds = [[1., 0.], [2.5, .2], [2.1, -.1]]
    for index, (dt, error, cycle) in enumerate(zip(durations, errors, cycle_speeds)):
        info = dict(elapsed_step_seconds=dt, velocity_error=error,
                    filtered_velocity_error=error, lateral_offset=0., tilt=0.,
                    reward_components={}, cycle_count=index + 1, cycle_velocity=cycle,
                    simulation_time=100 + sum(durations[:index + 1]), forward_distance=12.)
        metrics.add(np.zeros(2), 0., info)
    result = metrics.finish(info)
    windows = result["rmse_decomposition"]["windows"]
    assert [row["duration_seconds"] for row in windows] == [2., 3., 1.5]
    assert [row["complete_cycle_samples"] for row in windows] == [1, 1, 1]
    integral = sum(row["duration_seconds"] * np.square(row["velocity_rmse"])
                   for row in windows)
    np.testing.assert_allclose(integral, 6.5 * np.square(result["velocity_rmse"]))
    cycles = sum(row["complete_cycle_samples"] * np.square(row["cycle_velocity_rmse"])
                 for row in windows)
    np.testing.assert_allclose(cycles, 3 * np.square(result["cycle_velocity_rmse"]))
    np.testing.assert_allclose(np.sum([row["squared_error_fraction"] for row in windows], 0), 1.)
    assert result["velocity_rmse"][0] == pytest.approx(np.sqrt((6 + 2 + .75) / 6.5))


def test_unvisited_windows_are_missing_and_first_cycle_is_retained():
    metrics = EpisodeMetrics([2., 0.], 1.)
    info = dict(elapsed_step_seconds=.5, velocity_error=[-2., 0.],
                filtered_velocity_error=[-2., 0.], lateral_offset=0., tilt=0.,
                reward_components={}, cycle_count=1, cycle_velocity=[0., 0.],
                forward_distance=0.)
    metrics.add(np.zeros(2), 0., info)
    result = metrics.finish(info)
    assert result["cycle_velocity_rmse"] == [2., 0.]
    for row in result["rmse_decomposition"]["windows"][1:]:
        assert row["velocity_rmse"] is None
        assert row["cycle_velocity_rmse"] is None


def test_staged_command_scores_each_cycle_against_its_applied_speed():
    metrics = EpisodeMetrics([3., 0.], 1.)
    for cycle, command in enumerate((2.5, 2.75, 3.), start=1):
        info = dict(elapsed_step_seconds=1., velocity_error=[0., 0.],
                    filtered_velocity_error=[0., 0.], lateral_offset=0., tilt=0.,
                    reward_components={}, cycle_count=cycle, cycle_velocity=[command, 0.],
                    applied_command_m_s=command, forward_distance=command * cycle)
        metrics.add(np.zeros(2), 0., info)
    assert metrics.finish(info)["cycle_velocity_rmse"] == [0., 0.]


def test_retention_decision_cost_and_exit_bootstrap():
    """Use the decision peak, bootstrap dwell, and prefer physical failure at a boundary."""
    env = LocomotionEnv(task_mode="velocity", desired_velocity=[2., 0.], seed=93,
                        max_steps=2, action_limit=1, reward_version="speed-yaw-v1")
    env.retention_training = True
    env.reset()
    env.max_physics_heading_rad = .45
    env.exit_dwell_complete = True
    _, reward, done = env.step(np.zeros(2))
    info = env.last_info
    assert done and info["truncated"] and not info["terminated"]
    assert info["termination_reason"] == "exit_dwell"
    costs = info["reward_components"]
    assert costs["heading_peak"] == pytest.approx(
        -info["elapsed_step_seconds"] * (env.decision_peak_yaw / .2) ** 4
    )
    assert reward == pytest.approx(sum(costs.values()))
    env.reset()
    assert not env.exit_dwell_complete
    env.exit_dwell_complete = True
    env.initial_xyz[1] += 2.
    env.step(np.zeros(2))
    assert env.last_info["terminated"] and not env.last_info["truncated"]
