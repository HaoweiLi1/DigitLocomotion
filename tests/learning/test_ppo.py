"""PPO bounded mean and feature skip."""


import numpy as np
import pytest
import torch

from src.learning.ppo import PPOAgent


def test_bounded_mean_density_gradients_deterministic_action_and_reload(tmp_path):
    torch.manual_seed(181)
    agent = PPOAgent(4, [8], 2, 0.05, action_transform="bounded-mean-v1", initial_std=0.1)
    with torch.no_grad():
        agent.actor.mean[-1].weight.zero_()
        agent.actor.mean[-1].bias.copy_(torch.tensor([0.7, -2.0]))
    state = torch.zeros(4)
    dist = agent.actor.distribution(state)
    torch.testing.assert_close(dist.mean, torch.tensor([0.7, -2.0]).tanh())
    action, latent, log_prob, _ = agent.act(state.numpy(), deterministic=True)
    np.testing.assert_allclose(action, agent.actor(state).detach().numpy(), rtol=0, atol=2e-9)
    np.testing.assert_array_equal(latent, dist.mean.detach().numpy())
    assert log_prob == pytest.approx(float(dist.log_prob(torch.tensor(latent)).sum().detach()))
    samples = torch.tensor([[1.2, -1.3], [0.2, -0.4]])
    shifted = torch.distributions.Normal(dist.mean + 0.03, dist.scale)
    ratio = (agent.actor.log_prob(shifted, samples) - agent.actor.log_prob(dist, samples)).exp()
    expected = (shifted.log_prob(samples) - dist.log_prob(samples)).sum(-1).exp()
    torch.testing.assert_close(ratio, expected)
    dist.mean.sum().backward()
    torch.testing.assert_close(agent.actor.mean[-1].bias.grad,
                               1 - torch.tensor([0.7, -2.0]).tanh().square())
    path = tmp_path / "bounded.pt"
    agent.save_checkpoint(path)
    restored = PPOAgent(**agent.config)
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.choose_action(state.numpy()), action)
    legacy = PPOAgent(4, [8], 2, 0.05, action_transform="clip")
    with pytest.raises(ValueError, match="action_transform"):
        legacy.load_checkpoint(path)


def test_exploration_remains_effective_at_a_saturated_mean():
    torch.manual_seed(191)
    agent = PPOAgent(4, [8], 2, 1.0, action_transform="bounded-mean-v1", initial_std=0.04)
    with torch.no_grad():
        agent.actor.mean[-1].weight.zero_()
        agent.actor.mean[-1].bias.copy_(torch.tensor([8.0, -8.0]))
    states = torch.zeros(10000, 4)
    dist = agent.actor.distribution(states)
    samples = dist.sample()
    applied = samples.clamp(-1, 1)
    assert torch.all((applied.abs() < 0.999).float().mean(0) > 0.45)
    assert torch.all(applied.std(0) > 0.02)
    assert torch.isfinite(agent.actor.log_prob(dist, samples)).all()
    # The old clipped latent with the same raw means and deviation never changes the action.
    old_samples = torch.distributions.Normal(torch.tensor([8.0, -8.0]), 0.04).sample((10000,))
    assert torch.all(old_samples.clamp(-1, 1).std(0) == 0)


def test_zero_feature_skip_preserves_seeded_initialization_and_has_direct_gradients(tmp_path):
    config = dict(observations=[2, 3], actions=[0, 1])
    torch.manual_seed(163)
    baseline = PPOAgent(4, [8, 8], 2, 0.04)
    rng_before = torch.get_rng_state().clone()
    torch.manual_seed(163)
    agent = PPOAgent(4, [8, 8], 2, 0.04, feature_skip=config)
    torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
    for key, value in baseline.critic.state_dict().items():
        torch.testing.assert_close(agent.critic.state_dict()[key], value, rtol=0, atol=0)
    state = np.array([0.1, 0.3, -0.4, 0.6], dtype=np.float32)
    expected = baseline.act(state)
    torch.set_rng_state(rng_before)
    actual = agent.act(state)
    for value, wanted in zip(actual, expected):
        np.testing.assert_array_equal(value, wanted)
    tensor = torch.from_numpy(state)
    agent.actor.distribution(tensor).loc[0].backward()
    torch.testing.assert_close(agent.actor.feature_skip.grad,
                               torch.tensor([[-0.4, 0.6], [0.0, 0.0]]))
    with torch.no_grad():
        agent.actor.feature_skip[0, 0] = 0.2
    assert agent.choose_action(state)[0] < baseline.choose_action(state)[0]
    np.testing.assert_allclose(agent.actor(tensor).detach().numpy(), agent.choose_action(state),
                               atol=2e-9, rtol=0)
    path = tmp_path / "skip.pt"
    agent.save_checkpoint(path)
    restored = PPOAgent(**agent.config)
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.choose_action(state), agent.choose_action(state))
    with pytest.raises(ValueError, match="feature_skip"):
        baseline.load_checkpoint(path)
    for features in ([4], [1, 1], []):
        with pytest.raises(ValueError, match="indices"):
            PPOAgent(4, [8, 8], 2, 0.04,
                     feature_skip=dict(observations=features, actions=[0]))


def test_ppo_learns_positive_feature_feedback_for_an_analytical_bandit():
    torch.manual_seed(167)
    rng = np.random.default_rng(167)
    agent = PPOAgent(4, [8, 8], 2, 0.04, batch_size=256, epochs=1,
                     feature_skip=dict(observations=[2, 3], actions=[0, 1]))
    for _ in range(256):
        state = rng.normal(size=4)
        _, latent, log_prob, _ = agent.act(state)
        # The optimal first action has the sign of feature 2; no simulator is involved.
        reward = float(np.sign(latent[0] * state[2]))
        agent.remember(state, latent, log_prob, 0.0, reward, 0.0, True, True)
    agent.learn()
    assert agent.actor.feature_skip[0, 0].item() > 0
