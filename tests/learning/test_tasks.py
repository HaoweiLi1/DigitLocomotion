"""Heading and speed task versions."""

import mujoco
import numpy as np
import pytest

from src.learning.checkpoint import initialize_speed_actor
from src.learning.env import LocomotionEnv
from src.learning.ppo import PPOAgent
from src.learning.rollout import EpisodeMetrics


def test_half_episode_metrics_retain_fixed_boundary_when_a_rollout_ends_early():
    def run(steps):
        metrics = EpisodeMetrics([0.3, 0], 0.04, horizon_steps=4)
        distance = 0.0
        for i in range(1, steps + 1):
            speed = 0.3 if i <= 2 else 0.1
            distance += speed * 0.02
            info = dict(steps=i, elapsed_step_seconds=0.02, forward_distance=distance,
                        velocity_error=[speed - 0.3, 0], filtered_velocity_error=[0, 0],
                        lateral_offset=0.0, tilt=0.0, heading_error=0.1 * i,
                        reward_components={}, cycle_count=0)
            metrics.add(np.zeros(8), 0.0, info)
        return metrics.finish(info)

    full, early, before = run(4), run(3), run(1)
    assert full["first_half_mean_forward_speed"] == pytest.approx(0.3)
    assert full["second_half_mean_forward_speed"] == pytest.approx(0.1)
    assert early["second_half_mean_forward_speed"] == pytest.approx(0.1)
    assert early["second_half_duration_seconds"] == pytest.approx(0.02)
    assert before["second_half_mean_forward_speed"] is None
    assert before["second_half_duration_seconds"] == 0
    assert full["max_heading_error_radians"] == pytest.approx(0.4)


def make_env(**kwargs):
    return LocomotionEnv(task_mode="velocity", reward_version="speed-v1", action_limit=1.0,
                        desired_velocity=[1.0, 0.0], **kwargs)


def test_speed_actions_match_explicit_reference_and_yaw_corrections():
    """Compare the speed action against the same corrections applied directly at the gait and PD."""
    new = make_env(max_steps=12)
    old = make_env(max_steps=12)
    reference_update = old.gait.update
    tracking = old._tracking_torque
    action = np.array([0.1, -0.15, 0.5])

    def corrected(physics, command):
        command = command.copy()
        command[0] = (1.0 + 0.8 * action[2]) * min(physics.d.time / 2.0, 1.0)
        return reference_update(physics, command)

    def steer(q, dq, qd, dqd, stance):
        qd[[1, 7]] += 0.04 * action[:2]
        return tracking(q, dq, qd, dqd, stance)

    old.gait.update = corrected
    old._tracking_torque = steer
    assert new.reset().shape == (64,)
    old.reset()
    for _ in range(12):
        state, _, done = new.step(action)
        old.step(np.zeros(3))
        np.testing.assert_array_equal(new.physics.d.qpos, old.physics.d.qpos)
        np.testing.assert_array_equal(new.physics.d.qvel, old.physics.d.qvel)
        np.testing.assert_allclose(state[56:59], action)
        np.testing.assert_allclose(state[59:61], new.filtered_velocity)
        assert state[63] == pytest.approx(new.physics.d.time / 2)
        # The reward always tracks 1 m/s, not the corrected internal reference command.
        assert new.last_info["velocity_error"][0] == pytest.approx(new.physics.d.qvel[0] - 1)
        assert new.last_info["forward_command_correction_m_s"] == pytest.approx(0.4)
    assert done and new.last_info["truncated"] and not new.last_info["terminated"]
    new.reset()
    np.testing.assert_array_equal(new.reference_action, np.zeros(3))
    assert new.reference_velocity[0] == 0


def test_speed_heading_failure_and_action_boundary():
    env = make_env()
    env.reset()
    with pytest.raises(ValueError, match="3 bounded finite normalized"):
        env.step(np.array([0, 0, 1.01]))
    env.physics.d.qpos[3:7] = [np.cos(.3), 0, 0, np.sin(.3)]
    mujoco.mj_forward(env.physics.m, env.physics.d)
    _, _, done = env.step(np.zeros(3))
    assert done and env.last_info["terminated"] and not env.last_info["truncated"]
    assert env.last_info["termination_reason"] == "heading_boundary"
    assert env.last_info["reward_components"]["terminal"] == -10


def test_speed_observations_do_not_grow_with_forward_distance():
    env = make_env()
    env.reset()
    before = env._state()
    env.physics.d.qpos[0] += 60
    mujoco.mj_forward(env.physics.m, env.physics.d)
    np.testing.assert_array_equal(env._state(), before)


def test_speed_mean_transfer_preserves_action_and_uses_fresh_exploration(tmp_path):
    task = dict(reward_version="speed-v1", reference="alip", action_repeat=40,
                control_config={}, path_feedback={})
    source = PPOAgent(64, [16, 8], 3, 1, initial_std=.15,
                      feature_skip=dict(observations=[61, 62], actions=[0, 1]))
    source.config["task"] = task
    path = tmp_path / "speed.pt"
    source.save_checkpoint(path)
    target = PPOAgent(64, [16, 8], 3, 1, initial_std=.05,
                      feature_skip=dict(observations=[61, 62], actions=[0, 1]))
    assert initialize_speed_actor(path, target, task) == "speed-v1-mean-only-transfer"
    for state in np.random.default_rng(23).normal(size=(5, 64)):
        np.testing.assert_array_equal(source.choose_action(state), target.choose_action(state))
    np.testing.assert_allclose(target.actor.log_std.detach().exp(), .05)
    assert not target.optimizer.state and target.learn_steps == 0
    with pytest.raises(ValueError, match="matching action and controller"):
        initialize_speed_actor(path, target, {**task, "action_repeat": 20})


def test_symmetric_actions_preserve_physics_and_observations():
    old = make_env(max_steps=20)
    new = LocomotionEnv(task_mode="velocity", reward_version="speed-yaw-v1",
                        action_limit=1, desired_velocity=[1.0, 0.0], max_steps=20)
    np.testing.assert_array_equal(new.reset(), old.reset())
    assert new.action_dim == 2 and new.observation_dim == 64
    rng = np.random.default_rng(307)
    for action in rng.uniform(-.3, .3, (20, 2)):
        state, _, done = new.step(action)
        reference, _, ended = old.step(np.array([action[0], -action[0], action[1]]))
        np.testing.assert_array_equal(state, reference)
        np.testing.assert_array_equal(new.physics.d.qpos, old.physics.d.qpos)
        np.testing.assert_array_equal(new.physics.d.qvel, old.physics.d.qvel)
        assert done == ended
    new.reset()
    with pytest.raises(ValueError, match="2 bounded"):
        new.step(np.zeros(3))
