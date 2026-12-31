"""SAC and model-based additions and the algorithm training boundaries."""

import numpy as np
import pytest
import torch

from src.control.speed import HeadingSpeedFeedback
from src.learning.baselines import make_baseline, baseline_policy
from src.learning.rollout import run_episode
from src.learning.sac import SACAgent, StochasticActor, StochasticMLPActor
from src.native import _alip


@pytest.mark.parametrize("backbone", ["legacy", "mlp"])
def test_sac_density_and_reparameterized_gradient(backbone):
    torch.manual_seed(76)
    actor = (StochasticActor(1e-4, 4, [8, 8], 2, .3, initial_std=.2) if backbone == "legacy"
             else StochasticMLPActor(1e-4, 4, [8, 8], 2, .3, None, "tanh", initial_std=.2))
    state = torch.randn(6, 4)
    action, actual = actor.sample(state)
    distribution = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(actor.logits(state),
                                   actor.log_std_head(actor.features(state)).clamp(-20, 2).exp()),
        [torch.distributions.TanhTransform(), torch.distributions.AffineTransform(0, .3)],
    )
    torch.testing.assert_close(actual[:, 0], distribution.log_prob(action).sum(-1))
    (action.square().mean() + actual.mean()).backward()
    mean_weight = actor.mu.weight if backbone == "legacy" else actor.mean[-1].weight
    assert mean_weight.grad.abs().sum() > 0
    assert actor.log_std_head.weight.grad.abs().sum() > 0
    assert torch.all(action.abs() < .3)


def test_sac_terminal_and_truncation_targets_use_entropy_and_minimum_q():
    agent = SACAgent(1e-4, 1e-4, .9, 4, [8, 8], 2, 2, .01, "cpu", temperature=.2)
    for critic, value in ((agent.target_critic, 3.), (agent.target_critic2, 2.)):
        with torch.no_grad():
            for parameter in critic.parameters():
                parameter.zero_()
            critic.q.bias.fill_(value)
    state, reward, mask = torch.zeros(2, 4), torch.tensor([1., 1.]), torch.tensor([0., 1.])
    torch.manual_seed(9)
    _, log_prob = agent.actor.sample(state)
    torch.manual_seed(9)
    actual = agent.bellman_target(reward, state, mask)
    expected = reward[:, None] + .9 * mask[:, None] * (2 - .2 * log_prob)
    torch.testing.assert_close(actual, expected)
    assert actual[0] == 1
    assert not hasattr(agent, "target_actor")


@pytest.mark.parametrize("seed", [3, 13, 43])
def test_mpc_matches_independent_constrained_trajectory_optimization(seed):
    rng = np.random.default_rng(seed)
    impact = rng.normal(size=2)
    height, period = .95, .3
    positions, velocities, steps = [rng.normal(size=3) for _ in range(3)]
    lower, upper = np.full(3, -.7), np.full(3, .7)
    omega = np.sqrt(9.81 / height)
    A = np.array([[np.cosh(omega * period), np.sinh(omega * period) / omega],
                  [omega * np.sinh(omega * period), np.cosh(omega * period)]])

    def cost(u):
        state = impact.copy()
        total = .01 * np.sum((u - steps)**2)
        for k in range(3):
            state = A @ (state - [u[k], 0])
            total += .1 * (state[0] - positions[k])**2 + (state[1] - velocities[k])**2
        return total

    actual = _alip.alip_mpc_axis(impact, height, period, positions, velocities, steps, lower, upper)
    assert np.all(actual >= lower) and np.all(actual <= upper)
    # KKT conditions are sufficient for this strictly convex trajectory cost.
    for i in range(3):
        delta = np.eye(3)[i] * 1e-5
        gradient = (cost(actual + delta) - cost(actual - delta)) / 2e-5
        if actual[i] == pytest.approx(lower[i]):
            assert gradient >= -1e-5
        elif actual[i] == pytest.approx(upper[i]):
            assert gradient <= 1e-5
        else:
            assert abs(gradient) < 1e-5
    assert all(cost(actual) <= cost(candidate) + 1e-8
               for candidate in rng.uniform(lower, upper, (100, 3)))
    with pytest.raises(ValueError):
        _alip.alip_mpc_axis(impact, -1., period, positions, velocities, steps, lower, upper)


def test_hand_feedback_uses_physical_units_and_antiwindup():
    gains = dict(heading_kp=.5, heading_kd_s=.04, speed_feedforward_m_s=.5,
                 speed_kp=.3, speed_ki_per_s=.1)
    policy = HeadingSpeedFeedback(gains, .02)
    state = np.zeros(64)
    state[61:63] = [.2, .1]
    action = policy(state)
    np.testing.assert_allclose(action, [.3, -.3, .625])
    state[47], state[63] = -2, 1
    for _ in range(1000):
        action = policy(state)
    assert action[2] == 1 and policy.integral == 0
    state[47] = 1
    assert policy(state)[2] < 1 and policy.integral < 0


@pytest.mark.parametrize("method", ["pdpi", "mpc"])
def test_classical_model_execution_and_reset(method):
    env = make_baseline(method, max_steps=20, desired_velocity=[1, 0], seed=101)
    row = run_episode(env, baseline_policy(env))
    assert row["termination_reason"] == "time_limit"
    assert row["physics_steps"] == 800
    if method == "mpc":
        assert 20 <= env.gait.controller.mpc_updates <= 22
    env.reset()
    assert env.gait.controller.enable_mpc == (method == "mpc")


def test_classical_comparison_preserves_saved_controller_settings():
    from src.learning.baselines import original_controller_settings

    task = dict(reward_version="speed-v1", max_steps=3, action_repeat=40,
                desired_velocity=[1, 0], initial_velocity_noise=.02,
                control_config=make_baseline("pdpi").control_config,
                path_feedback=dict(position_gain=.4, velocity_gain=.3, max_lateral_velocity=.1))
    env = make_baseline(**original_controller_settings("mpc", task))
    assert env.control_config == task["control_config"]
    assert env.path_feedback == task["path_feedback"]


def test_mpc_mean_speed_describes_the_commanded_periodic_step():
    import json
    from src.paths import ROOT

    config = json.loads((ROOT / "tests/data/walking-2m.json").read_text())
    config["mpc_forward_reference"] = "period-mean-v1"
    env = make_baseline("mpc", control_config=config, max_steps=1)
    params = config["walking_parameters"]
    omega = np.sqrt(9.81 / params["zH_"])
    period = params["time_step_period_"]
    impact = 2.5 * env.effective_configuration()["mpc_forward_impact_scale"]
    assert 2 * impact * np.tanh(omega * period / 2) / omega == pytest.approx(2.5 * period)
    with pytest.raises(ValueError, match="ALIP-MPC"):
        make_baseline("pdpi", control_config=config, max_steps=1)


@pytest.mark.parametrize("reference", ["pdpi", "mpc"])
def test_scheduled_checkpoint_keeps_the_classical_gait(reference):
    """Use each controller's own schedule with the checkpoint's evaluation task."""
    from src.learning.baselines import original_controller_settings
    from src.paths import ROOT
    from src.walking import method_config

    policy = method_config("td3")
    task = torch.load(ROOT / policy["checkpoint"], map_location="cpu", weights_only=True)
    settings = original_controller_settings(reference, task["config"]["task"])
    method = method_config(f"alip-{reference}")
    assert settings["control_config"] == method["control"]
    assert settings["feedback_config"] == method["feedback"]
    assert make_baseline(**settings).method == reference
