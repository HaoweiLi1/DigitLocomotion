"""Fixed-temperature SAC with reparameterized bounded actions and twin target critics."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.learning.ddpg import ActorNetwork, MLPActor
from src.learning.td3 import TD3Agent


def _sample_bounded_gaussian(mean, log_std, action_limit):
    """Reparameterized tanh action and its scaled density, for either actor backbone."""
    distribution = torch.distributions.Normal(mean, log_std.clamp(-20, 2).exp())
    latent = distribution.rsample()
    jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    log_prob = (distribution.log_prob(latent) - jacobian
                - math.log(action_limit)).sum(dim=-1, keepdim=True)
    return action_limit * latent.tanh(), log_prob


class StochasticActor(ActorNetwork):
    """State-dependent diagonal Gaussian; densities include tanh and action-scale Jacobians."""

    def __init__(self, *args, initial_std=0.03, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_std_head = nn.Linear(self.fc_dims[-1], self.n_actions)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, math.log(initial_std))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.optimizer.param_groups[0]["lr"])

    def sample(self, state):
        mean = self.logits(state)
        return _sample_bounded_gaussian(
            mean, self.log_std_head(self.features(state)), self.action_limit
        )


class StochasticMLPActor(MLPActor):
    """SAC Gaussian with a transferable Linear/Tanh mean."""

    def __init__(self, *args, initial_std=0.03, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_std_head = nn.Linear(self.mean[-1].in_features, self.mean[-1].out_features)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, math.log(initial_std))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.optimizer.param_groups[0]["lr"])

    def sample(self, state):
        return _sample_bounded_gaussian(
            self.logits(state), self.log_std_head(self.features(state)), self.action_limit
        )


class SACAgent(TD3Agent):
    """Reuse replay/checkpoint transport, with SAC's own actor and Bellman updates.

    Temperature is fixed and saved, as in Spinning Up's SAC variant. Exploration comes from
    the learned Gaussian, never additive DDPG noise. There is no target actor or delayed update.
    """

    checkpoint_format = "DigitLocomotion SAC v1"
    network_names = ("actor", "critic", "critic2", "target_critic", "target_critic2")
    optimized_names = ("actor", "critic", "critic2")
    target_pairs = (("critic", "target_critic"), ("critic2", "target_critic2"))

    def __init__(self, *args, temperature=0.01, initial_std=0.03, **kwargs):
        if not np.isfinite([temperature, initial_std]).all() or temperature < 0 or initial_std <= 0:
            raise ValueError("SAC requires nonnegative temperature and positive initial_std")
        if kwargs.get("action_transform", "tanh") != "tanh":
            raise ValueError("SAC requires a stochastic tanh actor")
        super().__init__(*args, **kwargs)
        self.temperature = float(temperature)
        c = self.config
        for key in ("policy_delay", "target_noise", "noise_clip"):
            c.pop(key)
        c.update(temperature=temperature, initial_std=initial_std)
        options = dict(feature_skip=c.get("feature_skip"), initial_std=initial_std)
        actor = StochasticActor
        if c.get("actor_backbone") == "tanh-mlp":
            actor = StochasticMLPActor
            options["action_transform"] = "tanh"
        self.actor = actor(
            c["alpha"], c["input_dims"], c["fc_dims"], c["n_actions"], self.action_limit,
            **options,
        ).to(self.device)
        del self.target_actor

    @torch.no_grad()
    def choose_action(self, state, episode=0, turn_off_noise=True):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        action = self.actor(state) if turn_off_noise else self.actor.sample(state)[0]
        return action.cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def bellman_target(self, reward, next_state, mask):
        action, log_prob = self.actor.sample(next_state)
        value = torch.minimum(self.target_critic(next_state, action),
                              self.target_critic2(next_state, action))
        return reward[:, None] + self.gamma * mask[:, None] * (
            value - self.temperature * log_prob
        )

    def learn(self, update_actor=True):
        if self.memory.count < self.batch_size:
            return None
        state, action, reward, next_state, mask = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in self.memory.sample(self.batch_size)
        ]
        target = self.bellman_target(reward, next_state, mask)
        critics = (self.critic, self.critic2)
        q1, q2 = [critic(state, action) for critic in critics]
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if not torch.isfinite(critic_loss):
            raise FloatingPointError("Non-finite SAC critic loss")
        for critic in critics:
            critic.optimizer.zero_grad()
        critic_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(
            [p for critic in critics for p in critic.parameters()], 10., error_if_nonfinite=True
        )
        for critic in critics:
            critic.optimizer.step()
        metrics = dict(critic_loss=float(critic_loss.detach()), critic_grad_norm=float(critic_norm),
                       q_mean=float(q1.detach().mean()), target_q_mean=float(target.mean()),
                       actor_updated=False)
        if update_actor:
            for critic in critics:
                critic.requires_grad_(False)
            try:
                metrics.update(self._update_actor(state))
            finally:
                for critic in critics:
                    critic.requires_grad_(True)
        self.soft_update(self.tau)
        self.learn_steps += 1
        return metrics

    def _update_actor(self, state):
        """Update the stochastic actor while both critics are temporarily frozen."""
        metrics = {}
        sampled_action, log_prob = self.actor.sample(state)
        value = torch.minimum(self.critic(state, sampled_action),
                              self.critic2(state, sampled_action))
        logit_cost = F.relu(self.actor.logits(state).abs() - 2).square().mean()
        actor_loss = (self.temperature * log_prob - value).mean()
        actor_loss = actor_loss + self.actor_logit_penalty * logit_cost
        if self.actor_action_cost or self.memory.retention is not None:
            actor_loss = self._action_cost(actor_loss, self.actor(state), state, metrics)
        if self.memory.retention is not None:
            with torch.no_grad():
                sigma = self.actor.log_std_head(self.actor.features(state)).clamp(-20, 2).exp()
                for i, value in enumerate(sigma.mean(dim=0).tolist()):
                    metrics[f"pre_tanh_std_{i}"] = value
        if not torch.isfinite(actor_loss):
            raise FloatingPointError("Non-finite SAC actor loss")
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), 10.,
                                              error_if_nonfinite=True)
        self.actor.optimizer.step()
        return dict(**metrics, actor_loss=float(actor_loss.detach()),
                    actor_grad_norm=float(actor_norm),
                    entropy=float(-log_prob.detach().mean()), actor_updated=True)
