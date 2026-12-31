"""Numerical algorithm contracts and the shared residual task boundary."""

from argparse import Namespace
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from src.commands.train import resolve_task
from src.learning.ddpg import DDPGAgent
from src.learning.td3 import TD3Agent
from src.learning.ppo import PPOAgent, BoundedPolicy, advantages, clipped_objective
from src.learning.env import LocomotionEnv
from src.reference.alip import AlipReference, ControlInfeasible
from src.reference.fourier import FourierReference
from src.simulation.mujoco import MujocoSimulation
from src.paths import CONFIGS
from src.native import _alip, _closure


def off_policy(cls=TD3Agent, **kwargs):
    torch.set_num_threads(1)
    torch.manual_seed(18)
    return cls(
        alpha=1e-3,
        beta=1e-3,
        gamma=0.5,
        input_dims=4,
        fc_dims=[16, 8],
        n_actions=2,
        batch_size=4,
        tau=0.25,
        device="cpu",
        action_limit=0.02,
        **kwargs,
    )


def test_td3_minimum_target_terminal_mask_and_delayed_updates():
    agent = off_policy(target_noise=0)
    with torch.no_grad():
        for critic, value in [(agent.target_critic, 4), (agent.target_critic2, 2)]:
            for p in critic.parameters():
                p.zero_()
            critic.q.bias.fill_(value)
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    targets_before = [p.detach().clone() for p in agent.target_actor.parameters()]
    for terminal in [False, False, False, True]:
        agent.remember(np.zeros(4), np.zeros(2), 1.0, np.zeros(4), terminal)
    first = agent.learn()
    assert first["target_q_mean"] == pytest.approx(1.75)
    assert not first["actor_updated"]
    assert all(torch.equal(a, b) for a, b in zip(actor_before, agent.actor.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(targets_before, agent.target_actor.parameters()))
    second = agent.learn()
    assert second["actor_updated"]
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, agent.actor.parameters()))
    for old, online, target in zip(
        targets_before, agent.actor.parameters(), agent.target_actor.parameters()
    ):
        torch.testing.assert_close(target, 0.75 * old + 0.25 * online)
    assert all(
        p.grad is None and not p.requires_grad
        for name in ["target_actor", "target_critic", "target_critic2"]
        for p in getattr(agent, name).parameters()
    )


def test_td3_target_smoothing_units_and_bounds():
    agent = off_policy(target_noise=0.2, noise_clip=0.1)
    state = torch.zeros(10000, 4)
    nominal = agent.target_actor(state)
    smoothed = agent.target_actions(state)
    assert torch.max(smoothed.abs()) <= agent.action_limit
    assert torch.max((smoothed - nominal).abs()) <= 0.00200001
    assert torch.std(smoothed - nominal) > 0.001


def test_clipped_gaussian_preserves_latent_likelihood_and_checkpoint_contract(tmp_path):
    config = dict(input_dims=4, fc_dims=[8], n_actions=2, action_limit=.05,
                  action_transform="clip")
    agent = PPOAgent(**config)
    with torch.no_grad():
        agent.actor.mean[-1].weight.zero_()
        agent.actor.mean[-1].bias.copy_(torch.tensor([2., -3.]))
    action, latent, log_prob, _ = agent.act(np.zeros(4), deterministic=True)
    np.testing.assert_array_equal(action, [.05, -.05])
    dist = agent.actor.distribution(torch.zeros(4))
    assert log_prob == pytest.approx(float(dist.log_prob(torch.tensor(latent)).sum().detach()))
    assert log_prob != pytest.approx(float(dist.log_prob(torch.tensor([1., -1.])).sum().detach()))
    # Distinct tail samples produce the same physical action but retain distinct PPO ratios.
    dist = torch.distributions.Normal(dist.mean.double(), dist.scale.double())
    samples = torch.tensor([[2., -3.], [4., -4.]], dtype=torch.float64)
    shifted = torch.distributions.Normal(dist.mean + .1, dist.scale)
    ratio = (agent.actor.log_prob(shifted, samples)
             - agent.actor.log_prob(dist, samples)).exp()
    expected = (shifted.log_prob(samples) - dist.log_prob(samples)).sum(-1).exp()
    torch.testing.assert_close(ratio, expected)
    assert ratio[0] != ratio[1]
    path = tmp_path / "policy.pt"
    agent.save_checkpoint(path)
    restored = PPOAgent(**config)
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.choose_action(np.zeros(4)), action)
    with pytest.raises(ValueError, match="action_transform"):
        PPOAgent(**{**config, "action_transform": "tanh"}).load_checkpoint(path)


def test_ddpg_regularizer_can_recover_a_saturated_actor():
    agent = off_policy(DDPGAgent, actor_logit_penalty=0.01)
    with torch.no_grad():
        agent.actor.mu.weight.zero_()
        agent.actor.mu.bias.fill_(20)
    for _ in range(4):
        agent.remember(np.zeros(4), np.zeros(2), 0, np.zeros(4), True)
    before = agent.actor.logits(torch.zeros(4)).detach().clone()
    loss = agent.learn()
    assert loss["actor_grad_norm"] > 0
    assert torch.all(agent.actor.logits(torch.zeros(4)) < before)


def test_ddpg_critic_warmup_preserves_policy_then_allows_learning():
    agent = off_policy(DDPGAgent)
    for _ in range(4):
        agent.remember(np.zeros(4), np.zeros(2), 1.0, np.zeros(4), True)
    before = {
        name: [p.detach().clone() for p in getattr(agent, name).parameters()]
        for name in agent.network_names
    }
    loss = agent.learn(update_actor=False)
    assert not loss["actor_updated"] and agent.learn_steps == 1
    for name in ("actor", "target_actor"):
        assert all(
            torch.equal(a, b) for a, b in zip(before[name], getattr(agent, name).parameters())
        )
    for name in ("critic", "target_critic"):
        assert any(
            not torch.equal(a, b) for a, b in zip(before[name], getattr(agent, name).parameters())
        )
    assert not agent.actor.optimizer.state
    loss = agent.learn()
    assert loss["actor_updated"] and agent.learn_steps == 2
    assert any(not torch.equal(a, b) for a, b in zip(before["actor"], agent.actor.parameters()))


def test_ddpg_cli_critic_warmup_counts_real_updates(tmp_path):
    from src.commands.train import main

    output = tmp_path / "train"
    assert (
        main(
            argv=[
                "--algorithm",
                "ddpg",
                "--episodes",
                "1",
                "--max-steps",
                "12",
                "--batch-size",
                "4",
                "--warmup-steps",
                "4",
                "--critic-warmup-updates",
                "4",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    losses = [json.loads(line) for line in (output / "losses.jsonl").read_text().splitlines()]
    assert len(losses) > 4
    assert [loss["actor_updated"] for loss in losses] == [False] * 4 + [True] * (len(losses) - 4)
    for file in ("config.json", "effective_config.json"):
        assert json.loads((output / file).read_text())["critic_warmup_updates"] == 4
    report = json.loads((output / "report.json").read_text())
    assert report["completed"] and report["actor_parameters_changed"]


@pytest.mark.parametrize("algorithm", ["ppo"])
def test_critic_warmup_rejects_unsupported_algorithms(algorithm, tmp_path, capsys):
    from src.commands.train import main

    with pytest.raises(SystemExit) as exc:
        main(
            argv=[
                "--algorithm",
                algorithm,
                "--critic-warmup-updates",
                "4",
                "--output",
                str(tmp_path / "unused"),
            ]
        )
    assert exc.value.code == 2
    assert "Critic warmup is supported only for off-policy training" in capsys.readouterr().err
    assert not (tmp_path / "unused").exists()


def test_gae_bootstraps_truncation_but_does_not_cross_reset():
    # First transition is truncated, second is terminal, third is a rollout cut.
    adv, returns = advantages(
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([0.5, 1.0, 1.5]),
        torch.tensor([4.0, 99.0, 2.0]),
        torch.tensor([0.0, 1.0, 0.0]),
        torch.tensor([1.0, 1.0, 0.0]),
        gamma=0.5,
        gae_lambda=0.8,
    )
    torch.testing.assert_close(adv, torch.tensor([2.5, 1.0, 2.5]))
    torch.testing.assert_close(returns, torch.tensor([3.0, 2.0, 4.0]))
    adv, _ = advantages(
        torch.ones(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), 0.5, 0.8
    )
    torch.testing.assert_close(adv, torch.tensor([1.4, 1.0]))


def test_ppo_clipping_for_both_advantage_signs():
    log_prob = torch.tensor(
        [np.log(1.5), np.log(0.5), np.log(1.5), np.log(0.5)], requires_grad=True
    )
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    loss = clipped_objective(log_prob, torch.zeros(4), adv, 0.2)
    assert float(loss.detach()) == pytest.approx(-(1.2 + 0.5 - 1.5 - 0.8) / 4)
    loss.backward()
    assert log_prob.grad[0] == 0 and log_prob.grad[3] == 0
    assert log_prob.grad[1] < 0 and log_prob.grad[2] > 0


def test_ppo_squashed_density_matches_torch_transform():
    policy = BoundedPolicy(4, [16, 8], 2, 0.02, 0.15)
    dist = policy.distribution(torch.zeros(3, 4))
    latent = torch.tensor([[-0.5, 0.3], [0.1, -0.2], [0.7, 0.8]])
    transformed = torch.distributions.TransformedDistribution(
        dist,
        [
            torch.distributions.TanhTransform(cache_size=1),
            torch.distributions.AffineTransform(0.0, 0.02),
        ],
    )
    expected = transformed.log_prob(0.02 * latent.tanh()).sum(-1)
    torch.testing.assert_close(policy.log_prob(dist, latent), expected)
    assert torch.isfinite(policy.log_prob(dist, torch.full_like(latent, 30))).all()


@pytest.mark.parametrize("limit", [0.05, 0.025, 0.1])
def test_ppo_saturation_does_not_round_past_action_limits(limit):
    agent = PPOAgent(4, [16, 8], 2, limit)
    with torch.no_grad():
        agent.actor.mean[-1].weight.zero_()
        agent.actor.mean[-1].bias.copy_(torch.tensor([30.0, -30.0]))
    action = agent.choose_action(np.zeros(4), 0, True)
    np.testing.assert_array_equal(action, [limit, -limit])


def test_ppo_value_updates_continue_after_policy_kl_stop():
    torch.set_num_threads(1)
    torch.manual_seed(53)
    joint = PPOAgent(
        4, [16, 8], 2, 0.02, alpha=0.02, beta=0.005,
        batch_size=8, epochs=3, target_kl=1e-6,
    )
    rng = np.random.default_rng(53)
    for _ in range(32):
        state = rng.normal(size=4)
        _, latent, logp, value = joint.act(state)
        joint.remember(state, latent, logp, value, 1.0, 0.0, True, True)
    independent = deepcopy(joint)
    independent.value_updates = "independent"
    random_state = torch.get_rng_state()
    baseline = joint.learn()
    torch.set_rng_state(random_state)
    result = independent.learn()
    assert baseline["kl_early_stop"] and result["kl_early_stop"]
    assert 0 < result["actor_updates"] == baseline["actor_updates"] < 12
    assert result["critic_updates"] == result["optimizer_steps"] == 12
    assert baseline["critic_updates"] == baseline["actor_updates"]
    # After the same policy updates, later critic steps must not move Adam's actor or its momentum.
    for left, right in zip(joint.actor.parameters(), independent.actor.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        for key in joint.optimizer.state[left]:
            torch.testing.assert_close(
                joint.optimizer.state[left][key], independent.optimizer.state[right][key],
                rtol=0, atol=0,
            )
    probe = torch.zeros(4)
    assert abs(independent.value(probe) - 1.0) < abs(joint.value(probe) - 1.0)
    assert not independent.rollout


def test_ppo_value_only_update_and_legacy_checkpoint(tmp_path):
    torch.manual_seed(71)
    agent = PPOAgent(4, [16, 8], 2, 0.02, batch_size=4, epochs=2, value_updates="independent")
    for _ in range(8):
        state = np.zeros(4)
        _, latent, logp, value = agent.act(state)
        agent.remember(state, latent, logp + 2.0, value, 1.0, 0.0, True, True)
    before = [p.detach().clone() for p in agent.actor.parameters()]
    result = agent.learn()
    assert result["actor_updates"] == 0 and result["critic_updates"] == 4
    assert agent.value(np.zeros(4)) > 0
    assert all(torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))
    path = tmp_path / "policy.pt"
    agent.save_checkpoint(path)
    saved = torch.load(path, weights_only=True)
    saved["config"].pop("value_updates")
    torch.save(saved, path)
    restored = PPOAgent(**saved["config"])
    restored.load_checkpoint(path)
    assert restored.value_updates == "joint"
    np.testing.assert_array_equal(
        agent.choose_action(np.zeros(4)), restored.choose_action(np.zeros(4))
    )


@pytest.mark.parametrize(
    "algorithm,mode", [("ppo", "joint"), ("ppo", "independent"), ("ddpg", None), ("td3", None)]
)
def test_training_budget_truncates_and_flushes_updates(algorithm, mode, tmp_path):
    from src.commands.train import main

    output = tmp_path / "train"
    args = [
        "--algorithm", algorithm, "--total-steps", "13", "--max-steps", "8",
        "--batch-size", "4", "--warmup-steps", "4", "--rollout-steps", "10",
        "--epochs", "2", "--output", str(output),
    ]
    if mode:
        args += ["--ppo-value-updates", mode]
    assert main(argv=args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["completed"] and report["global_control_steps"] == 13
    assert report["requested_control_steps"] == 13 and report["requested_episodes"] is None
    assert [r["steps"] for r in report["episodes"]] == [8, 5]
    last = report["episodes"][-1]
    assert last["termination_reason"] == "training_budget"
    assert last["truncated"] and not last["terminated"]
    assert last["reward_totals"]["terminal"] == 0
    losses = [json.loads(line) for line in (output / "losses.jsonl").read_text().splitlines()]
    assert losses[-1]["control_step"] == 12 and report["real_gradient_updates"] > 0
    assert (output / "checkpoint.pt").exists()
    if algorithm == "ppo":
        evaluation = tmp_path / "sampled"
        assert main(evaluate=True, argv=[
            "--checkpoint", str(output / "checkpoint.pt"), "--episodes", "1",
            "--stochastic-policy", "--output", str(evaluation),
        ]) == 0
        sampled = json.loads((evaluation / "report.json").read_text())
        assert sampled["real_gradient_updates"] == 0 and not sampled["actor_parameters_changed"]
        assert json.loads((evaluation / "config.json").read_text())["stochastic_policy"]


@pytest.mark.parametrize("algorithm", ["ddpg", "td3", "ppo"])
def test_learning_updates_and_checkpoint_round_trip(algorithm, tmp_path):
    torch.set_num_threads(1)
    np.random.seed(41)
    if algorithm == "ppo":
        agent = PPOAgent(4, [16, 8], 2, 0.02, batch_size=4, rollout_steps=8, epochs=2)
        for i in range(8):
            state = np.random.normal(size=4)
            action, latent, logp, value = agent.act(state)
            agent.remember(state, latent, logp, value, float(action.sum()), 0.0, i == 7, i == 7)
    else:
        agent = off_policy(DDPGAgent if algorithm == "ddpg" else TD3Agent)
        for _ in range(8):
            agent.remember(np.random.normal(size=4), np.zeros(2), 1.0, np.zeros(4), False)
    initial = [p.detach().clone() for p in agent.actor.parameters()]
    agent.learn()
    if algorithm == "td3":
        agent.learn()
    assert any(not torch.equal(a, b) for a, b in zip(initial, agent.actor.parameters()))
    path = tmp_path / "policy.pt"
    agent.save_checkpoint(path)
    restored = type(agent)(**agent.config, device="cpu")
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(
        agent.choose_action(np.zeros(4), 0, True), restored.choose_action(np.zeros(4), 0, True)
    )
    assert restored.learn_steps == agent.learn_steps


def test_checkpoint_task_inherits_duration_noise_and_version():
    previous = dict(
        task_mode="goal", max_steps=3000, initial_velocity_noise=0.013, action_limit=0.015
    )
    task, overrides = resolve_task(Namespace(seed=17, pd_config=None), previous)
    assert task["max_steps"] == 3000 and task["initial_velocity_noise"] == 0.013
    assert task["reward_version"] == "instant-v1" and task["task_mode"] == "goal"
    assert task["control_config"] == json.loads((CONFIGS / "walking_pd.json").read_text())
    assert not overrides
    with pytest.raises(ValueError, match="task mismatch"):
        resolve_task(Namespace(seed=17, pd_config=None, task_mode="velocity"), previous)


def test_native_parameters_apply_on_every_reset_and_unknown_keys_fail():
    config = json.loads((CONFIGS / "walking_pd.json").read_text())
    config["walking_parameters"].update(time_step_period_=0.4, zH_=0.94)
    env = LocomotionEnv(control_config=config, max_steps=1)
    for _ in range(2):
        env.reset()
        assert env.gait.controller.step_period == 0.4
        assert env.gait.controller.walking_height == 0.94
        assert env.effective_configuration()["native"]["zH_"] == 0.94
    with pytest.raises(ValueError, match="Unsupported"):
        AlipReference(walking_parameters={"unused_parameter": 1})
    config.pop("walking_parameters")
    inherited = LocomotionEnv(control_config=config)
    assert inherited.control_config["walking_parameters"] == inherited.gait.effective_parameters()


def test_expected_ik_failure_is_terminal_and_reset_is_complete(monkeypatch):
    env = LocomotionEnv(max_steps=1)
    original_state = env.reset()
    update = env.gait.update

    def failure(*args):
        raise ControlInfeasible("IK unreachable")

    monkeypatch.setattr(env.gait, "update", failure)
    next_state, reward, done = env.step(np.zeros(4))
    assert done and env.last_info["terminated"] and not env.truncated
    assert env.last_info["termination_reason"] == "control_infeasible"
    assert reward == -10 and np.isfinite(next_state).all()
    agent = off_policy(DDPGAgent)
    agent.remember(np.zeros(4), np.zeros(2), reward, np.zeros(4), env.last_info["terminated"])
    assert agent.memory.bootstrap_mask[0] == 0
    monkeypatch.setattr(env.gait, "update", update)
    np.testing.assert_array_equal(env.reset(), original_state)
    assert env.steps == env.physics_steps == env.target_limit_events == 0
    env.step(np.zeros(4))


@pytest.mark.parametrize("nonfinite", [False, True])
def test_unknown_or_nonfinite_control_failures_abort(monkeypatch, nonfinite):
    env = LocomotionEnv(max_steps=1)
    env.reset()

    def failure(*args):
        if nonfinite:
            env.physics.d.qvel[0] = np.nan
            raise ControlInfeasible("IK unreachable")
        raise RuntimeError("unexpected model error")

    monkeypatch.setattr(env.gait, "update", failure)
    with pytest.raises(FloatingPointError if nonfinite else RuntimeError):
        env.step(np.zeros(4))


def test_final_targets_are_bounded_and_reward_diagnostics_sum(monkeypatch):
    env = LocomotionEnv(
        max_steps=1, action_repeat=1, task_mode="velocity", reward_version="filtered-v2"
    )
    state = env.reset()
    assert len(state) == 62
    reference, control = env._reference, env.pd.update
    captured = []

    def outside_limits():
        q, dq, qd, dqd, stance = reference()
        qd[env.action_indices] = env.target_bounds[env.action_indices, 1]
        dqd[env.action_indices] = 1.0
        return q, dq, qd, dqd, stance

    def record_target(q, dq, qd, dqd, stance):
        captured.append((qd.copy(), dqd.copy()))
        return control(q, dq, qd, dqd, stance)

    monkeypatch.setattr(env, "_reference", outside_limits)
    monkeypatch.setattr(env.pd, "update", record_target)
    _, reward, _ = env.step(np.full(4, env.action_limit))
    assert np.all(captured[0][0][:12] <= env.target_bounds[:, 1])
    assert np.all(captured[0][1][env.action_indices] == 0)
    assert env.last_info["target_limit_events"] == 4
    assert reward == pytest.approx(sum(env.last_info["reward_components"].values()))
    assert env.last_info["torque_saturation_fraction"] == env.pd.torque_limit_events / 12
    assert env.last_info["filtered_velocity"] == pytest.approx(env._state()[-2:])


def test_saved_controller_config_is_not_mutated_by_environment():
    config = json.loads((CONFIGS / "walking_pd.json").read_text())
    before = deepcopy(config)
    env = LocomotionEnv(control_config=config)
    env.pd.kp["kp_knee_st"] = 123
    assert config == before


def test_reference_velocity_is_copied_before_target_limiting():
    env = LocomotionEnv(max_steps=1)
    env.reset()
    _, _, _, dqd, _ = env._reference()
    original = env.gait.target_velocity.copy()
    dqd[:] = 123
    np.testing.assert_array_equal(env.gait.target_velocity, original)


@pytest.mark.parametrize(
    "failure,expected",
    [
        (_closure.FourierResidualError("unreachable"), ControlInfeasible),
        (RuntimeError("Fourier closure solver residual exceeds 1e-8"), RuntimeError),
        (RuntimeError("Non-finite Fourier closure solution"), RuntimeError),
        (RuntimeError("Wrong input shapes!"), RuntimeError),
    ],
)
def test_fourier_failure_classification_preserves_program_errors(failure, expected):
    physics = MujocoSimulation()
    physics.initialize()
    config = json.loads((CONFIGS / "fourier.json").read_text())
    reference = FourierReference()
    reference.initialize(
        *[
            np.asarray(config[k])
            for k in ["fourier_coefficients", "initial_target_position", "initial_target_velocity"]
        ]
    )

    class FailingClosure:
        def solve(self, *args):
            raise failure

    reference.closure = FailingClosure()
    with pytest.raises(expected) as raised:
        reference.update(physics.m, physics.d)
    assert type(raised.value) is expected


@pytest.mark.parametrize("failure,expected", [
    (_alip.WalkingIKInfeasible("unreachable"), ControlInfeasible),
    (RuntimeError("Walking IK failed: rank, limits, or convergence; no command committed"),
     RuntimeError),
])
def test_walking_ik_failure_type(failure, expected):
    """Translate only the native infeasibility exception and retain its detail."""
    class Controller:
        walking_ik_failure = "knee limit"

        def update(self, *args):
            raise failure

    physics = MujocoSimulation()
    physics.initialize()
    reference = AlipReference()
    reference.initialize()
    reference.controller = Controller()
    with pytest.raises(expected) as raised:
        reference.update(physics)
    assert type(raised.value) is expected
    if expected is ControlInfeasible:
        assert raised.value.__cause__ is failure and "knee limit" in str(raised.value)
