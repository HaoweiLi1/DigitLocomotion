"""PPO-Clip with a bounded Gaussian policy and termination-aware GAE."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from src.learning.features import feature_skip_indices


def advantages(rewards, values, next_values, terminated, episode_ends, gamma, gae_lambda):
    """Bootstrap time limits, but never carry an advantage across an episode reset."""
    delta = rewards + gamma * (1 - terminated) * next_values - values
    result = torch.zeros_like(delta)
    carry = 0.0
    for t in reversed(range(len(delta))):
        carry = delta[t] + gamma * gae_lambda * (1 - episode_ends[t]) * carry
        result[t] = carry
    return result, result + values


def clipped_objective(log_prob, old_log_prob, advantage, clip_ratio):
    ratio = (log_prob - old_log_prob).exp()
    return -torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage
    ).mean()


def mlp(input_dims, hidden, output_dims, output_gain):
    layers = []
    for source, destination in zip([input_dims, *hidden], [*hidden, output_dims]):
        layer = nn.Linear(source, destination)
        nn.init.orthogonal_(layer.weight, math.sqrt(2))
        nn.init.zeros_(layer.bias)
        layers += [layer, nn.Tanh()]
    layers.pop()
    nn.init.orthogonal_(layers[-1].weight, output_gain)
    return nn.Sequential(*layers)


class BoundedPolicy(nn.Module):
    def __init__(self, input_dims, hidden, n_actions, action_limit, initial_std, feature_skip=None,
                 action_transform="tanh"):
        super().__init__()
        if action_transform not in ("tanh", "clip", "bounded-mean-v1"):
            raise ValueError("PPO action transform must be tanh, clip or bounded-mean-v1")
        self.action_transform = action_transform
        self.mean = mlp(input_dims, hidden, n_actions, 0.01)
        # One standard deviation for every action, or one per action.
        std = torch.as_tensor(initial_std, dtype=torch.float32)
        self.log_std = nn.Parameter(std.expand(n_actions).clone().log())
        self.action_limit = float(action_limit)
        self.feature_skip = None
        if feature_skip is not None:
            self.skip_observations, self.skip_actions = feature_skip_indices(
                feature_skip, input_dims, n_actions
            )
            # Zero initialization preserves the mean and consumes no additional random draws.
            self.feature_skip = nn.Parameter(torch.zeros(
                len(self.skip_actions), len(self.skip_observations)
            ))

    def _location(self, states):
        mean = self.mean(states)
        if self.feature_skip is not None:
            mean = mean.clone()
            mean[..., self.skip_actions] = mean[..., self.skip_actions] + F.linear(
                states[..., self.skip_observations], self.feature_skip
            )
        return mean

    def distribution(self, states):
        location = self._location(states)
        if self.action_transform == "bounded-mean-v1":
            # Add exploration after bounding the mean, so saturation cannot erase all noise.
            location = location.tanh()
        return Normal(location, self.log_std.clamp(-5, 1).exp())

    def log_prob(self, distribution, latent):
        # Clipped Gaussian PPO optimizes the sampled latent policy. Clipped actions have
        # boundary probability masses, so evaluating their Normal density would be wrong.
        if self.action_transform != "tanh":
            return distribution.log_prob(latent).sum(-1)
        # Store the pre-tanh sample: inverting a saturated action loses its density.
        log_jacobian = math.log(self.action_limit) + 2 * (
            math.log(2) - latent - F.softplus(-2 * latent)
        )
        return (distribution.log_prob(latent) - log_jacobian).sum(-1)

    def forward(self, states):
        location = self._location(states)
        return self.action_limit * (
            location.clamp(-1, 1) if self.action_transform == "clip" else location.tanh()
        )


class PPOAgent:
    checkpoint_format = "DigitLocomotion PPO v1"

    def __init__(
        self,
        input_dims,
        fc_dims,
        n_actions,
        action_limit,
        alpha=3e-4,
        beta=1e-3,
        gamma=0.999,
        batch_size=128,
        rollout_steps=2048,
        epochs=10,
        gae_lambda=0.95,
        clip_ratio=0.2,
        target_kl=0.01,
        entropy_coef=0.0,
        initial_std=0.15,
        value_updates="joint",
        update_version="ppo-v1",
        action_transform="tanh",
        feature_skip=None,
        device="cpu",
    ):
        if min(rollout_steps, epochs, batch_size) < 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("Invalid PPO rollout or GAE configuration")
        stds = np.asarray(initial_std, dtype=float)
        if (not 0 < clip_ratio < 1 or target_kl <= 0 or entropy_coef < 0
                or stds.shape not in ((), (n_actions,)) or not np.all(stds > 0)):
            raise ValueError("Invalid PPO policy configuration")
        if value_updates not in ("joint", "independent"):
            raise ValueError("PPO value updates must be joint or independent")
        if update_version not in ("ppo-v1", "ppo-robust-v2"):
            raise ValueError("Unknown PPO update version")
        if update_version == "ppo-robust-v2" and value_updates != "independent":
            raise ValueError("Robust PPO requires independent value updates")
        self.config = dict(
            input_dims=input_dims,
            fc_dims=list(fc_dims),
            n_actions=n_actions,
            action_limit=action_limit,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            batch_size=batch_size,
            rollout_steps=rollout_steps,
            epochs=epochs,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            target_kl=target_kl,
            entropy_coef=entropy_coef,
            initial_std=initial_std,
            value_updates=value_updates,
        )
        if update_version != "ppo-v1":
            self.config["update_version"] = update_version
        if action_transform != "tanh":
            self.config["action_transform"] = action_transform
        self.device = torch.device(device)
        self.gamma, self.action_limit = gamma, action_limit
        self.rollout_steps, self.batch_size, self.epochs = rollout_steps, batch_size, epochs
        self.gae_lambda, self.clip_ratio = gae_lambda, clip_ratio
        self.target_kl, self.entropy_coef = target_kl, entropy_coef
        self.value_updates = value_updates
        self.update_version = update_version
        self.actor = BoundedPolicy(
            input_dims, fc_dims, n_actions, action_limit, initial_std, feature_skip,
            action_transform,
        ).to(self.device)
        if feature_skip is not None:
            self.config["feature_skip"] = {key: list(value) for key, value in feature_skip.items()}
        self.critic = mlp(input_dims, fc_dims, 1, 1.0).to(self.device)
        self.optimizer = torch.optim.Adam(
            [
                dict(params=self.actor.parameters(), lr=alpha),
                dict(params=self.critic.parameters(), lr=beta),
            ]
        )
        self.rollout = []
        self.learn_steps = 0

    @torch.no_grad()
    def act(self, state, deterministic=False):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        distribution = self.actor.distribution(state)
        latent = distribution.mean if deterministic else distribution.sample()
        # A float32 copy of limits such as 0.05 can round above the allowed bound.
        normalized = latent.double().cpu().numpy()
        action = np.clip(
            self.action_limit * (
                np.tanh(normalized) if self.actor.action_transform == "tanh" else normalized
            ),
            -self.action_limit,
            self.action_limit,
        )
        return (
            action,
            latent.cpu().numpy(),
            float(self.actor.log_prob(distribution, latent)),
            float(self.critic(state).squeeze(-1)),
        )

    def choose_action(self, state, episode=0, turn_off_noise=True):
        return self.act(state, deterministic=turn_off_noise)[0]

    @torch.no_grad()
    def value(self, state):
        return float(
            self.critic(torch.as_tensor(state, dtype=torch.float32, device=self.device)).squeeze(-1)
        )

    def remember(self, state, latent, log_prob, value, reward, next_value, terminated, episode_end):
        self.rollout.append(
            (
                state.copy(),
                latent.copy(),
                log_prob,
                value,
                reward,
                next_value,
                terminated,
                episode_end,
            )
        )

    def learn(self):
        if not self.rollout:
            return None
        state, latent, old_log_prob, value, reward, next_value, terminal, ends = [
            torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
            for x in zip(*self.rollout)
        ]
        advantage, returns = advantages(
            reward, value, next_value, terminal, ends, self.gamma, self.gae_lambda
        )
        if len(advantage) > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        policy_metrics, value_metrics = [], []
        stopped = False
        for _ in range(self.epochs):
            for indices in torch.randperm(len(state), device=self.device).split(self.batch_size):
                if not stopped:
                    distribution = self.actor.distribution(state[indices])
                    log_prob = self.actor.log_prob(distribution, latent[indices])
                    log_ratio = log_prob - old_log_prob[indices]
                    with torch.no_grad():
                        kl = (log_ratio.exp() - 1 - log_ratio).mean()
                    if not torch.isfinite(kl):
                        raise FloatingPointError("Non-finite PPO policy ratio")
                    stopped = kl > 1.5 * self.target_kl
                if stopped and self.value_updates == "joint":
                    break
                value_loss = F.mse_loss(self.critic(state[indices]).squeeze(-1), returns[indices])
                loss = 0.5 * value_loss
                if not stopped:
                    policy_loss = clipped_objective(
                        log_prob, old_log_prob[indices], advantage[indices], self.clip_ratio
                    )
                    entropy = -self.actor.log_prob(distribution, distribution.rsample()).mean()
                    loss = policy_loss + loss - self.entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")
                # Adam skips actor parameters after KL stopping only when their gradients are None.
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.update_version == "ppo-robust-v2":
                    # A large critic error must not suppress an otherwise valid policy gradient.
                    actor_norm = nn.utils.clip_grad_norm_(
                        self.actor.parameters(), 0.5, error_if_nonfinite=True
                    )
                    critic_norm = nn.utils.clip_grad_norm_(
                        self.critic.parameters(), 0.5, error_if_nonfinite=True
                    )
                    norm = torch.sqrt(actor_norm.square() + critic_norm.square())
                else:
                    norm = nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()),
                        0.5,
                        error_if_nonfinite=True,
                    )
                self.optimizer.step()
                self.learn_steps += 1
                value_metrics.append(
                    dict(critic_loss=float(value_loss.detach()), grad_norm=float(norm))
                )
                if not stopped:
                    policy_metrics.append(
                        dict(
                            actor_loss=float(policy_loss.detach()),
                            entropy=float(entropy.detach()),
                            approximate_kl=float(kl),
                            clip_fraction=float(
                                (log_ratio.detach().exp().sub(1).abs() > self.clip_ratio)
                                .float()
                                .mean()
                            ),
                        )
                    )
            if stopped and self.value_updates == "joint":
                break
        self.rollout.clear()
        metrics = dict(
            optimizer_steps=len(value_metrics),
            actor_updates=len(policy_metrics),
            critic_updates=len(value_metrics),
            kl_early_stop=bool(stopped),
        )
        if self.update_version == "ppo-robust-v2":
            with torch.no_grad():
                distribution = self.actor.distribution(state)
                log_ratio = self.actor.log_prob(distribution, latent) - old_log_prob
                full_kl = float((log_ratio.exp() - 1 - log_ratio).mean())
            if not math.isfinite(full_kl):
                raise FloatingPointError("Non-finite full-rollout PPO KL")
            actor_group = self.optimizer.param_groups[0]
            old_lr = actor_group["lr"]
            if full_kl > self.target_kl * 1.5:
                actor_group["lr"] = max(self.config["alpha"] / 10, old_lr / 1.5)
            elif full_kl < self.target_kl / 2:
                actor_group["lr"] = min(self.config["alpha"], old_lr * 1.5)
            metrics.update(full_rollout_kl=full_kl, actor_learning_rate=actor_group["lr"])
        for rows in (policy_metrics, value_metrics):
            if rows:
                metrics.update({k: float(np.mean([row[k] for row in rows])) for k in rows[0]})
        return metrics

    def save_checkpoint(self, path):
        torch.save(
            dict(
                format=self.checkpoint_format,
                config=self.config,
                learn_steps=self.learn_steps,
                actor=self.actor.state_dict(),
                critic=self.critic.state_dict(),
                optimizer=self.optimizer.state_dict(),
            ),
            path,
        )

    def load_checkpoint(self, path):
        saved = torch.load(path, map_location=self.device, weights_only=True)
        if saved.get("format") != self.checkpoint_format:
            raise ValueError("Expected a PPO checkpoint")
        for key in ("input_dims", "fc_dims", "n_actions", "action_limit"):
            if saved["config"][key] != self.config[key]:
                raise ValueError(f"Checkpoint configuration mismatch: {key}")
        if saved["config"].get("action_transform", "tanh") != self.actor.action_transform:
            raise ValueError("Checkpoint configuration mismatch: action_transform")
        if saved["config"].get("feature_skip") != self.config.get("feature_skip"):
            raise ValueError("Checkpoint configuration mismatch: feature_skip")
        self.actor.load_state_dict(saved["actor"])
        self.critic.load_state_dict(saved["critic"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.learn_steps = saved["learn_steps"]
