"""TD3: twin critics, bounded target smoothing and delayed policy/target updates."""

import torch
from torch.nn import functional as F
from src.learning.ddpg import DDPGAgent, CriticNetwork


class TD3Agent(DDPGAgent):
    checkpoint_format = "DigitLocomotion TD3 v1"
    network_names = DDPGAgent.network_names + ("critic2", "target_critic2")
    optimized_names = DDPGAgent.optimized_names + ("critic2",)
    target_pairs = DDPGAgent.target_pairs + (("critic2", "target_critic2"),)

    def __init__(self, *args, policy_delay=2, target_noise=0.2, noise_clip=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        if policy_delay < 1 or min(target_noise, noise_clip) < 0:
            raise ValueError("Invalid TD3 delay or target noise")
        self.policy_delay = int(policy_delay)
        self.target_noise, self.noise_clip = target_noise, noise_clip
        self.config.update(
            policy_delay=policy_delay, target_noise=target_noise, noise_clip=noise_clip
        )
        c = self.config
        self.critic2 = CriticNetwork(
            c["beta"], c["input_dims"], c["fc_dims"], c["n_actions"], self.action_limit
        ).to(self.device)
        self.target_critic2 = CriticNetwork(
            c["beta"], c["input_dims"], c["fc_dims"], c["n_actions"], self.action_limit
        ).to(self.device)
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        self.target_critic2.requires_grad_(False)

    @torch.no_grad()
    def target_actions(self, next_state):
        action = self.target_actor(next_state)
        noise = torch.randn_like(action) * (self.target_noise * self.action_limit)
        noise = noise.clamp(
            -self.noise_clip * self.action_limit, self.noise_clip * self.action_limit
        )
        return (action + noise).clamp(-self.action_limit, self.action_limit)

    def learn(self, update_actor=True):
        if self.memory.count < self.batch_size:
            return None
        state, action, reward, next_state, mask = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in self.memory.sample(self.batch_size)
        ]
        with torch.no_grad():
            next_action = self.target_actions(next_state)
            next_q = torch.minimum(
                self.target_critic(next_state, next_action),
                self.target_critic2(next_state, next_action),
            )
            target = reward[:, None] + self.gamma * mask[:, None] * next_q
        q1, q2 = self.critic(state, action), self.critic2(state, action)
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite TD3 critic loss")
        critics = (self.critic, self.critic2)
        for critic in critics:
            critic.optimizer.zero_grad()
        loss.backward()
        critic_norm = torch.nn.utils.clip_grad_norm_(
            list(self.critic.parameters()) + list(self.critic2.parameters()),
            10.0,
            error_if_nonfinite=True,
        )
        for critic in critics:
            critic.optimizer.step()
        self.learn_steps += 1
        metrics = dict(
            critic_loss=float(loss.detach()),
            critic_grad_norm=float(critic_norm),
            q_mean=float(q1.detach().mean()),
            q2_mean=float(q2.detach().mean()),
            target_q_mean=float(target.mean()),
            actor_updated=False,
        )
        if update_actor and self.learn_steps % self.policy_delay == 0:
            for critic in critics:
                critic.requires_grad_(False)
            self.actor.optimizer.zero_grad()
            logit_cost = F.relu(self.actor.logits(state).abs() - 2.0).square().mean()
            mu = self.actor(state)
            actor_loss = (
                -self.critic(state, mu).mean()
                + self.actor_logit_penalty * logit_cost
            )
            if self.actor_action_cost or self.memory.retention is not None:
                actor_loss = self._action_cost(actor_loss, mu, state, metrics)
            if not torch.isfinite(actor_loss):
                raise FloatingPointError("Non-finite TD3 actor loss")
            actor_loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), 10.0, error_if_nonfinite=True
            )
            self.actor.optimizer.step()
            for critic in critics:
                critic.requires_grad_(True)
            metrics.update(
                actor_loss=float(actor_loss.detach()),
                actor_grad_norm=float(norm),
                actor_logit_cost=float(logit_cost.detach()),
                actor_updated=True,
            )
        if self.learn_steps % self.policy_delay == 0:
            self.soft_update(self.tau, update_actor=update_actor)
        return metrics
