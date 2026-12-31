"""DDPG with bounded deterministic actions, replay and optional learned feature paths."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from src.learning.features import feature_skip_indices
from src.learning.ppo import mlp


class MLPActor(nn.Module):
    """Trainable PPO mean architecture without Gaussian exploration state.

    States have shape (..., input_dims); actions have shape (..., n_actions) in the
    configured action-limit units. The feature layout retains the observation's units/frame.
    """

    def __init__(self, alpha, input_dims, fc_dims, n_actions, action_limit, feature_skip,
                 action_transform):
        super().__init__()
        self.mean = mlp(input_dims, fc_dims, n_actions, 0.01)
        self.action_limit = float(action_limit)
        self.action_transform = action_transform
        self.feature_skip = None
        if feature_skip is not None:
            self.skip_observations, self.skip_actions = feature_skip_indices(
                feature_skip, input_dims, n_actions
            )
            self.feature_skip = nn.Parameter(torch.zeros(
                len(self.skip_actions), len(self.skip_observations)
            ))
        self.optimizer = optim.Adam(self.parameters(), lr=alpha)

    def features(self, state: torch.Tensor) -> torch.Tensor:
        """Return the final hidden features, shape (..., fc_dims[-1])."""
        for layer in list(self.mean.children())[:-1]:
            state = layer(state)
        return state

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        mean = self.mean(state)
        if self.feature_skip is not None:
            mean = mean.clone()
            mean[..., self.skip_actions] += F.linear(
                state[..., self.skip_observations], self.feature_skip
            )
        return mean

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        mean = self.logits(state)
        return self.action_limit * (
            mean.clamp(-1, 1) if self.action_transform == "clip" else mean.tanh()
        )


class ActorNetwork(nn.Module):
    def __init__(self, alpha, input_dims, fc_dims, n_actions, action_limit=0.05,
                 feature_skip=None):
        super(ActorNetwork, self).__init__()
        self.input_dims = input_dims
        self.fc_dims = fc_dims
        self.n_actions = n_actions
        self.action_limit = float(action_limit)
        self.fc1 = nn.Linear(self.input_dims, self.fc_dims[0])
        f1 = 1.0 / np.sqrt(self.fc1.weight.data.size()[0])
        torch.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        torch.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        self.bn1 = nn.LayerNorm(self.fc_dims[0])

        self.fc2 = nn.Linear(self.fc_dims[0], self.fc_dims[1])
        f2 = 1.0 / np.sqrt(self.fc2.weight.data.size()[0])
        torch.nn.init.uniform_(self.fc2.weight.data, -f2, f2)
        torch.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = nn.LayerNorm(self.fc_dims[1])

        self.mu = nn.Linear(self.fc_dims[1], self.n_actions)
        f3 = 0.01 / np.sqrt(self.mu.weight.data.size()[0])
        torch.nn.init.uniform_(self.mu.weight.data, -f3, f3)
        torch.nn.init.uniform_(self.mu.bias.data, -f3, f3)

        self.feature_skip = None
        if feature_skip is not None:
            self.skip_observations, self.skip_actions = feature_skip_indices(
                feature_skip, input_dims, n_actions
            )
            self.feature_skip = nn.Parameter(torch.zeros(
                len(self.skip_actions), len(self.skip_observations)
            ))
        self.optimizer = optim.Adam(self.parameters(), lr=alpha)

    def features(self, state):
        """Shared hidden representation for deterministic and stochastic actors."""
        x = self.fc1(state)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        return x

    def logits(self, state):
        mean = self.mu(self.features(state))
        if self.feature_skip is not None:
            mean = mean.clone()
            mean[..., self.skip_actions] = mean[..., self.skip_actions] + F.linear(
                state[..., self.skip_observations], self.feature_skip
            )
        return mean

    def forward(self, state):
        return self.action_limit * torch.tanh(self.logits(state))


class CriticNetwork(nn.Module):
    def __init__(self, beta, input_dims, fc_dims, n_actions, action_limit=0.05):
        super(CriticNetwork, self).__init__()
        self.input_dims = input_dims
        self.fc_dims = fc_dims
        self.n_actions = n_actions
        self.action_limit = float(action_limit)
        self.fc1 = nn.Linear(self.input_dims, self.fc_dims[0])
        f1 = 1.0 / np.sqrt(self.fc1.weight.data.size()[0])
        torch.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        torch.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        self.bn1 = nn.LayerNorm(self.fc_dims[0])

        self.fc2 = nn.Linear(self.fc_dims[0], self.fc_dims[1])
        f2 = 1.0 / np.sqrt(self.fc2.weight.data.size()[0])
        torch.nn.init.uniform_(self.fc2.weight.data, -f2, f2)
        torch.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = nn.LayerNorm(self.fc_dims[1])

        self.action_value = nn.Linear(self.n_actions, self.fc_dims[1])
        self.q = nn.Linear(self.fc_dims[1], 1)
        f3 = 0.001 / np.sqrt(self.q.weight.data.size()[0])
        torch.nn.init.uniform_(self.q.weight.data, -f3, f3)
        torch.nn.init.uniform_(self.q.bias.data, -f3, f3)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)

    def forward(self, state, action):
        state_value = self.fc1(state)
        state_value = self.bn1(state_value)
        state_value = F.relu(state_value)
        state_value = self.fc2(state_value)
        state_value = self.bn2(state_value)

        action_value = F.relu(self.action_value(action / self.action_limit))
        state_action_value = F.relu(torch.add(state_value, action_value))
        state_action_value = self.q(state_action_value)

        return state_action_value


class GaussianNoise:
    def __init__(self, mu, sigma=0.001):
        self.mu = mu
        self.sigma = sigma

    def sample(self):
        return np.random.normal(self.mu, self.sigma)


class ReplayBuffer:
    def __init__(self, max_size, input_shape, n_actions):
        self.retention = None
        self.capacity = max_size
        self.count = 0
        self.state_memory = np.zeros((self.capacity, input_shape))
        self.action_memory = np.zeros((self.capacity, n_actions))
        self.reward_memory = np.zeros(self.capacity)
        self.next_state_memory = np.zeros((self.capacity, input_shape))
        self.bootstrap_mask = np.zeros(self.capacity, dtype=np.float32)

    def append(self, state, action, reward, next_state, done):
        index = self.count % self.capacity
        self.state_memory[index] = state
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.next_state_memory[index] = next_state
        self.bootstrap_mask[index] = 1 - done
        self.count += 1

    def sample(self, batch_size):
        max_mem = min(self.count, self.capacity)
        batch = (self.retention.sample() if self.retention is not None
                 else np.random.choice(max_mem, batch_size, replace=False))
        states = self.state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        next_state = self.next_state_memory[batch]
        terminal = self.bootstrap_mask[batch]
        return states, actions, rewards, next_state, terminal


class DDPGAgent:
    checkpoint_format = "DigitRL residual DDPG v2"
    network_names = ("actor", "critic", "target_actor", "target_critic")
    optimized_names = ("actor", "critic")
    target_pairs = (("actor", "target_actor"), ("critic", "target_critic"))

    def __init__(
        self,
        alpha,
        beta,
        gamma,
        input_dims,
        fc_dims,
        n_actions,
        batch_size,
        tau,
        device,
        max_size=50000,
        action_limit=0.05,
        noise_sigma=0.005,
        actor_logit_penalty=0.0,
        feature_skip=None,
        actor_backbone="layernorm-relu",
        action_transform="tanh",
        actor_action_cost=0.,
    ):
        if actor_backbone not in ("layernorm-relu", "tanh-mlp"):
            raise ValueError("Unknown deterministic actor backbone")
        if action_transform not in ("tanh", "clip"):
            raise ValueError("Deterministic actor transform must be tanh or clip")
        if actor_backbone == "layernorm-relu" and action_transform != "tanh":
            raise ValueError("The legacy actor requires tanh actions")
        self.gamma = gamma
        self.tau = tau
        self.memory = ReplayBuffer(max_size, input_dims, n_actions)
        self.batch_size = batch_size
        self.action_limit = float(action_limit)
        self.actor_logit_penalty = float(actor_logit_penalty)
        self.config = dict(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            input_dims=input_dims,
            fc_dims=list(fc_dims),
            n_actions=n_actions,
            batch_size=batch_size,
            tau=tau,
            max_size=max_size,
            action_limit=action_limit,
            actor_logit_penalty=actor_logit_penalty,
        )
        if not np.isfinite(actor_action_cost) or actor_action_cost < 0:
            raise ValueError("Expected a finite nonnegative actor action cost")
        self.actor_action_cost = float(actor_action_cost)
        if self.actor_action_cost:
            self.config["actor_action_cost"] = self.actor_action_cost
        if feature_skip is not None:
            self.config["feature_skip"] = {
                name: list(indices) for name, indices in feature_skip.items()
            }
        actor_class = ActorNetwork
        actor_options = {}
        if actor_backbone == "tanh-mlp":
            self.config.update(actor_backbone=actor_backbone, action_transform=action_transform)
            actor_class = MLPActor
            actor_options["action_transform"] = action_transform

        self.actor = actor_class(
            alpha, input_dims, fc_dims, n_actions=n_actions, action_limit=action_limit,
            feature_skip=feature_skip, **actor_options,
        )
        self.critic = CriticNetwork(
            beta, input_dims, fc_dims, n_actions=n_actions, action_limit=action_limit
        )

        self.target_actor = actor_class(
            alpha, input_dims, fc_dims, n_actions=n_actions, action_limit=action_limit,
            feature_skip=feature_skip, **actor_options,
        )
        self.target_critic = CriticNetwork(
            beta, input_dims, fc_dims, n_actions=n_actions, action_limit=action_limit
        )

        self.device = torch.device(device)
        for network in (self.actor, self.critic, self.target_actor, self.target_critic):
            network.to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_actor.requires_grad_(False)
        self.target_critic.requires_grad_(False)
        self.learn_steps = 0

        self.noise = GaussianNoise(mu=np.zeros(n_actions), sigma=noise_sigma)

    def choose_action(self, state, episode, turn_off_noise):
        self.actor.eval()
        state = torch.tensor(state, dtype=torch.float).to(self.device)
        with torch.no_grad():
            mu = self.actor(state)
        if turn_off_noise:
            mu_prime = mu
        else:
            mu_prime = mu + torch.tensor(
                self.noise.sample(), dtype=torch.float
            ).to(self.device)
        self.actor.train()
        return np.clip(
            mu_prime.cpu().detach().numpy().astype(np.float64),
            -self.action_limit,
            self.action_limit,
        )

    def remember(self, state, action, reward, new_state, done):
        self.memory.append(state, action, reward, new_state, done)

    def soft_update(self, tau, update_actor=True):
        # Interpolate frozen target parameters without building a gradient graph.
        with torch.no_grad():
            for online_name, target_name in self.target_pairs:
                if online_name == "actor" and not update_actor:
                    continue
                online, target = getattr(self, online_name), getattr(self, target_name)
                for (name, source), destination in zip(
                    online.named_parameters(), target.parameters()
                ):
                    if not source.requires_grad:
                        destination.copy_(source)
                    else:
                        destination.copy_(tau * source + (1 - tau) * destination)

    def _action_cost(self, loss, mean, state, metrics):
        """Apply the schedule's deterministic actor cost on the current minibatch."""
        metrics["base_actor_loss"] = float(loss.detach())
        if self.memory.retention is not None:
            cost = self.memory.retention.cost(state, mean, metrics)
            metrics["retention_cost"] = float(cost.detach())
        else:
            cost = self.actor_action_cost * (mean / self.action_limit).square().mean()
            metrics["actor_action_cost"] = float(cost.detach())
        return loss + cost

    def learn(self, update_actor=True):
        if self.memory.count < self.batch_size:
            return
        state, action, reward, next_state, bootstrap_mask = self.memory.sample(self.batch_size)
        state = torch.tensor(state, dtype=torch.float).to(self.device)
        action = torch.tensor(action, dtype=torch.float).to(self.device)
        reward = torch.tensor(reward, dtype=torch.float).to(self.device)
        next_state = torch.tensor(next_state, dtype=torch.float).to(self.device)
        bootstrap_mask = torch.tensor(bootstrap_mask).to(self.device)

        self.target_actor.eval()
        self.target_critic.eval()
        self.critic.eval()
        q_eval = self.critic.forward(state, action)  # Q(s, a)
        with torch.no_grad():
            next_action = self.target_actor(next_state)
            q_next = self.target_critic(next_state, next_action)
            q_target = reward[:, None] + self.gamma * q_next * bootstrap_mask[:, None]

        self.critic.train()
        self.critic.optimizer.zero_grad()
        critic_loss = F.mse_loss(q_target, q_eval)
        if not torch.isfinite(critic_loss):
            raise FloatingPointError("Non-finite DDPG critic loss")
        critic_loss.backward()
        critic_norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 10.0, error_if_nonfinite=True
        )
        self.critic.optimizer.step()

        metrics = {
            "critic_loss": float(critic_loss.detach()),
            "critic_grad_norm": float(critic_norm),
            "q_mean": float(q_eval.detach().mean()),
            "target_q_mean": float(q_target.mean()),
            "actor_updated": update_actor,
        }
        if update_actor:
            self.critic.eval()
            self.critic.requires_grad_(False)
            self.actor.optimizer.zero_grad()
            mu = self.actor.forward(state)
            self.actor.train()
            actor_loss = -self.critic.forward(state, mu)
            actor_loss = torch.mean(actor_loss)
            # Penalize the measured failure of large pre-tanh values, not small residuals.
            logit_cost = F.relu(self.actor.logits(state).abs() - 2.0).square().mean()
            actor_loss = actor_loss + self.actor_logit_penalty * logit_cost
            if self.actor_action_cost or self.memory.retention is not None:
                actor_loss = self._action_cost(actor_loss, mu, state, metrics)
            if not torch.isfinite(actor_loss):
                raise FloatingPointError("Non-finite DDPG actor loss")
            actor_loss.backward()
            actor_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), 10.0, error_if_nonfinite=True
            )
            self.actor.optimizer.step()
            self.critic.requires_grad_(True)
            metrics.update(
                actor_loss=float(actor_loss.detach()),
                actor_grad_norm=float(actor_norm),
                actor_logit_cost=float(logit_cost.detach()),
            )

        self.soft_update(self.tau, update_actor=update_actor)
        self.learn_steps += 1
        return metrics

    def save_checkpoint(self, path):
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": self.checkpoint_format,
                "config": self.config,
                "learn_steps": self.learn_steps,
                **{name: getattr(self, name).state_dict() for name in self.network_names},
                **{
                    name + "_optimizer": getattr(self, name).optimizer.state_dict()
                    for name in self.optimized_names
                },
            },
            path,
        )

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("format") != self.checkpoint_format:
            raise ValueError(
                "Expected a v2 residual checkpoint; historical four-state checkpoints "
                "are incompatible"
            )
        for key in ("input_dims", "fc_dims", "n_actions", "action_limit"):
            if checkpoint["config"][key] != self.config[key]:
                raise ValueError(f"Checkpoint configuration mismatch: {key}")
        if checkpoint["config"].get("feature_skip") != self.config.get("feature_skip"):
            raise ValueError("Checkpoint configuration mismatch: feature_skip")
        for key, default in (("actor_backbone", "layernorm-relu"), ("action_transform", "tanh")):
            if checkpoint["config"].get(key, default) != self.config.get(key, default):
                raise ValueError(f"Checkpoint configuration mismatch: {key}")
        for name in self.network_names:
            getattr(self, name).load_state_dict(checkpoint[name])
        for name in self.optimized_names:
            getattr(self, name).optimizer.load_state_dict(checkpoint[name + "_optimizer"])
        self.learn_steps = checkpoint["learn_steps"]
