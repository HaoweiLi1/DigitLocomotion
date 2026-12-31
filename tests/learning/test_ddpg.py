"""Regressions for control timing, physical observations and DDPG targets."""

from src.paths import ROOT
import numpy as np
import pytest
import mujoco
import torch
from src.learning.env import LocomotionEnv
from src.learning.ddpg import DDPGAgent
from src.simulation.mujoco import MujocoSimulation
from src.simulation.mapping import digit_sole_pose, digit_id
from src.reference.fourier import FourierReference
from src import robot as utils
import json


def test_rl_decimation_truncation_and_physical_observations():
    env = LocomotionEnv(max_steps=1)
    state = env.reset()
    env.physics.d.qvel[3] = 0.2
    changed = env._state()
    assert state.shape == (60,) and changed[43] == pytest.approx(0.2)
    assert np.isfinite(state).all() and np.all(state[52:54] == 1)
    _, _, done = env.step(np.zeros(4))
    assert done and env.truncated and not env.last_info["terminated"]
    assert env.physics_steps == 40 and env.physics.d.time == pytest.approx(0.02)
    env.reset()
    env.physics.d.qpos[1] = env.initial_xyz[1] - 0.301
    assert env._reason() == "lateral_boundary"
    env.reset()
    env.physics.d.qpos[3:7] = [np.cos(0.5), np.sin(0.5), 0, 0]
    assert env._reason() == "fall"


def test_ddpg_bellman_masks_and_target_initialization():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    np.random.seed(17)
    a = DDPGAgent(1e-4, 1e-3, 0.5, 60, [16, 8], 4, 4, 0.005, "cpu", action_limit=0.02)
    for original, target in zip(a.actor.parameters(), a.target_actor.parameters()):
        assert torch.equal(original, target) and not target.requires_grad
    with torch.no_grad():
        for p in a.target_critic.parameters():
            p.zero_()
        a.target_critic.q.bias.fill_(2.0)
    for terminal in (False, False, False, True):
        a.remember(np.zeros(60), np.zeros(4), 1.0, np.zeros(60), terminal)
    loss = a.learn()
    # Three bootstrapping transitions and one true terminal; sampling has no duplicates.
    assert loss["target_q_mean"] == pytest.approx(1.75)
    assert a.learn_steps == 1 and all(np.isfinite(v) for v in loss.values())
    assert all(p.requires_grad for p in a.critic.parameters())
    action = a.choose_action(np.zeros(60), 1000, False)
    assert np.all(abs(action) <= 0.02) and a.noise.sigma > 0


def test_ddpg_polyak_update_matches_the_requested_fraction():
    a = DDPGAgent(1e-4, 1e-3, 0.995, 4, [16, 8], 2, 4, 0.25, "cpu", action_limit=0.02)
    for source, target, offset in (
        (a.actor, a.target_actor, 1.0),
        (a.critic, a.target_critic, 2.0),
    ):
        previous = [p.detach().clone() for p in target.parameters()]
        with torch.no_grad():
            for p in source.parameters():
                p.add_(offset)
        a.soft_update(0.25)
        for old, new in zip(previous, target.parameters()):
            torch.testing.assert_close(new, old + 0.25 * offset)


def test_ddpg_actor_ascends_known_q_and_targets_receive_no_gradient():
    torch.manual_seed(21)
    np.random.seed(21)
    a = DDPGAgent(1e-3, 1e-3, 0.995, 4, [16, 8], 2, 4, 0.005, "cpu", action_limit=0.02)
    # Known Q increases with each action; this detects a reversed actor objective
    # or an accidentally detached action-to-critic gradient.
    a.critic.forward = lambda state, action: action.sum(dim=1, keepdim=True) + a.critic.q.bias
    state = np.zeros(4)
    before = a.choose_action(state, 0, True)
    for _ in range(4):
        a.remember(state, np.zeros(2), 0.0, state, True)
    a.learn()
    after = a.choose_action(state, 0, True)
    assert np.all(after > before)
    assert all(
        p.grad is None for net in (a.target_actor, a.target_critic) for p in net.parameters()
    )
    assert all(p.requires_grad for p in a.critic.parameters())


def test_continuous_task_does_not_end_at_the_short_distance_goal():
    env = LocomotionEnv(max_steps=1, task_mode="velocity")
    env.reset()
    env.physics.d.qpos[0] = env.initial_xyz[0] + 0.31
    mujoco.mj_forward(env.physics.m, env.physics.d)
    assert env._reason() is None
    _, reward, done = env.step(np.zeros(4))
    assert done and env.truncated and not env.last_info["terminated"]
    assert env.last_info["termination_reason"] == "time_limit"
    assert env.last_info["reward_components"]["progress"] == 0.0
    dt = env.last_info["elapsed_step_seconds"]
    tilt = env.last_info["tilt"]
    lateral = env.last_info["lateral_offset"]
    error = np.asarray(env.last_info["velocity_error"])
    assert reward == pytest.approx(
        dt * (1.0 - 20 * np.dot(error, error) - 2 * tilt**2 - lateral**2)
    )


def test_rl_phase_uses_actual_stance_switches_instead_of_global_clock():
    env = LocomotionEnv(max_steps=40, task_mode="velocity")
    env.reset()
    switches = []
    last = env.stance
    for _ in range(32):
        state, _, _ = env.step(np.zeros(4))
        if last != env.stance:
            switches.append(env.stance_start_time)
        last = env.stance
    assert len(switches) == 2
    period = env.gait.controller.step_period
    expected = 2 * np.pi * (env.physics.d.time - switches[-1]) / period
    np.testing.assert_allclose(state[49:51], [np.sin(expected), np.cos(expected)], atol=1e-12)
    assert abs(switches[-1] - 2 * period) > 1e-5
    env.reset()
    assert env.stance_start_time == 0.0


@pytest.mark.parametrize("filename", ["digit-v3-armfixed-visiblecollision.xml", "digit-v3.xml"])
def test_sole_pose_matches_the_physical_foot_transform(filename):
    p = MujocoSimulation(ROOT / "models/digit" / filename)
    p.initialize()
    for side, direction in [("left", -1), ("right", 1)]:
        R, pos = digit_sole_pose(p.m, p.d, side)
        toe = digit_id(p.m, mujoco.mjtObj.mjOBJ_BODY, side + "-toe-roll")
        endR = np.array(
            [
                [0, -direction, 0],
                [direction * 0.5, 0, -direction * np.sin(np.pi / 3)],
                [np.sin(np.pi / 3), 0, 0.5],
            ]
        )
        expectedR = p.d.xmat[toe].reshape(3, 3) @ endR
        expectedp = p.d.xpos[toe] + p.d.xmat[toe].reshape(3, 3) @ np.array(
            [0, direction * 0.05456, -0.0315]
        )
        np.testing.assert_allclose(R, expectedR, atol=1e-7)
        np.testing.assert_allclose(pos, expectedp, atol=1e-10)


def test_fourier_base_output_uses_the_same_euler_convention_as_observation():
    p = MujocoSimulation()
    p.initialize()
    cfg = json.loads((ROOT / "configs/fourier.json").read_text())
    r = FourierReference()
    o = utils.read_mujoco(p.m, p.d, r.observation)
    r.initialize(
        np.asarray(cfg["fourier_coefficients"]),
        np.asarray(o.motor.position[:12]),
        np.zeros(12),
        False,
    )
    *_, base, desired = r.update(p.m, p.d)
    assert np.linalg.norm(desired[:3] - base[:3]) < 0.02
    assert np.linalg.norm(desired[3:] - base[3:]) < 0.03
