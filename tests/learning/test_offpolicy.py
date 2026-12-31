"""Off-policy mean transfer, critic warmup and continuation on supported speed tasks."""

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from src.commands.train import main
from src.learning.checkpoint import initialize_speed_actor
from src.learning.ddpg import DDPGAgent
from src.learning.env import LocomotionEnv
from src.learning.ppo import PPOAgent
from src.learning.sac import SACAgent
from src.learning.td3 import TD3Agent


def test_sac_does_not_silently_reinterpret_deterministic_actor_options():
    settings = dict(alpha=1e-6, beta=1e-4, gamma=0.999, input_dims=64, fc_dims=[128, 64],
                    n_actions=2, batch_size=8, tau=0.005, device="cpu", action_limit=1)
    SACAgent(**settings)
    stochastic_mlp = SACAgent(**settings, actor_backbone="tanh-mlp")
    action, density = stochastic_mlp.actor.sample(torch.zeros(3, 64))
    assert action.shape == (3, 2) and torch.isfinite(density).all()
    assert not hasattr(stochastic_mlp, "target_actor")
    for option in [{"action_transform": "clip"}, {"action_transform": "bounded-mean-v1"}]:
        with pytest.raises(ValueError, match="stochastic tanh"):
            SACAgent(**settings, **option)


def test_sac_speed_transfer_preserves_mean_and_resets_exploration(tmp_path):
    settings = dict(alpha=1e-6, beta=1e-4, gamma=0.999, input_dims=64, fc_dims=[128, 64],
                    n_actions=2, batch_size=4, tau=0.005, device="cpu", action_limit=1,
                    actor_backbone="tanh-mlp",
                    feature_skip=dict(observations=[61, 62], actions=[0]))
    env = LocomotionEnv(reward_version="speed-yaw-v1", task_mode="velocity", action_limit=1,
                        desired_velocity=[1.5, 0])
    task = dict(reward_version="speed-yaw-v1", reference="alip", action_repeat=40,
                control_config=env.control_config, path_feedback=env.path_feedback)
    source = SACAgent(**settings, initial_std=0.2)
    source.config["task"] = task
    path = tmp_path / "sac.pt"
    source.save_checkpoint(path)
    target = SACAgent(**settings, initial_std=0.015)
    critics = {name: deepcopy(getattr(target, name).state_dict())
               for name in target.network_names if "critic" in name}
    initialize_speed_actor(path, target, task)
    states = torch.from_numpy(np.random.default_rng(230001).normal(size=(32, 64)).astype("f"))
    torch.testing.assert_close(source.actor(states), target.actor(states), rtol=0, atol=0)
    torch.testing.assert_close(target.actor.log_std_head.bias,
                               torch.full((2,), np.log(.015)))
    assert target.memory.count == 0 and not target.actor.optimizer.state
    for name, expected in critics.items():
        for key, value in expected.items():
            torch.testing.assert_close(getattr(target, name).state_dict()[key], value,
                                       rtol=0, atol=0)
    with pytest.raises(ValueError, match="matching speed task"):
        initialize_speed_actor(path, target, {**task, "reward_version": "speed-v1"})
    out = tmp_path / "training"
    assert main(argv=["--algorithm", "sac", "--initialize-from", str(path),
                      "--reward-version", "speed-yaw-v1", "--action-limit", "1",
                      "--desired-velocity", "1.5", "0", "--total-steps", "18",
                      "--max-steps", "6", "--warmup-steps", "12", "--batch-size", "4",
                      "--output", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["real_gradient_updates"] == 6
    assert report["actor_parameters_changed"]
    assert main(evaluate=True, argv=["--checkpoint", str(out / "checkpoint.pt"),
                                     "--max-steps", "6", "--episodes", "1", "--output",
                                     str(tmp_path / "evaluation")]) == 0


@pytest.fixture
def source(tmp_path):
    env = LocomotionEnv(reward_version="speed-yaw-v1", task_mode="velocity", action_limit=1,
                        desired_velocity=[1.5, 0])
    task = dict(reward_version="speed-yaw-v1", reference="alip", action_repeat=40,
                control_config=env.control_config, path_feedback=env.path_feedback)
    agent = PPOAgent(64, [128, 64], 2, 1, action_transform="clip",
                     feature_skip=dict(observations=[61, 62, 54], actions=[0, 1]))
    agent.config["task"] = task
    with torch.no_grad():
        agent.actor.feature_skip.copy_(torch.tensor([[1.8, 0.3, 0.0], [0.0, 0.0, 0.7]]))
    path = tmp_path / "ppo.pt"
    agent.save_checkpoint(path)
    return agent, path, task


@pytest.mark.parametrize("cls", [DDPGAgent, TD3Agent, SACAgent])
def test_reject_ppo_initialization(source, cls):
    """Even dimensionally compatible PPO means cannot initialize off-policy actors."""
    _, path, task = source
    target = cls(1e-6, 1e-4, .999, 64, [128, 64], 2, 8, .005, "cpu", action_limit=1,
                 actor_backbone="tanh-mlp")
    with pytest.raises(ValueError, match="same algorithm"):
        initialize_speed_actor(path, target, task)


@pytest.mark.parametrize("algorithm", ["ddpg", "td3"])
def test_same_algorithm_speed_actor_transfer(source, tmp_path, algorithm):
    _, _, task = source
    cls = DDPGAgent if algorithm == "ddpg" else TD3Agent
    settings = dict(alpha=1e-6, beta=1e-4, gamma=.999, tau=.005,
                    input_dims=64, fc_dims=[128, 64], n_actions=2, action_limit=1,
                    actor_backbone="tanh-mlp", action_transform="clip", batch_size=4,
                    feature_skip=dict(observations=[61, 62, 54], actions=[0, 1]))
    trained = cls(**settings, device="cpu")
    trained.config["task"] = task
    path = tmp_path / "source-offpolicy.pt"
    trained.save_checkpoint(path)
    fresh = cls(**settings, device="cpu")
    critics = {name: deepcopy(getattr(fresh, name).state_dict())
               for name in fresh.network_names if "critic" in name}
    initialize_speed_actor(path, fresh, task)
    states = torch.from_numpy(np.random.default_rng(240001).normal(size=(32, 64)).astype("f"))
    torch.testing.assert_close(trained.actor(states), fresh.actor(states), rtol=0, atol=0)
    torch.testing.assert_close(fresh.actor(states), fresh.target_actor(states), rtol=0, atol=0)
    assert fresh.memory.count == fresh.learn_steps == 0 and not fresh.actor.optimizer.state
    for name, expected in critics.items():
        for key, value in expected.items():
            torch.testing.assert_close(getattr(fresh, name).state_dict()[key], value,
                                       rtol=0, atol=0)
    other = TD3Agent if algorithm == "ddpg" else DDPGAgent
    with pytest.raises(ValueError, match="matching speed task"):
        initialize_speed_actor(path, other(**settings, device="cpu"), task)
    out = tmp_path / "adaptation"
    assert main(argv=["--algorithm", algorithm, "--initialize-from", str(path),
                      "--reward-version", "speed-yaw-v1", "--action-limit", "1",
                      "--desired-velocity", "2", "0", "--total-steps", "18",
                      "--max-steps", "6", "--warmup-steps", "12", "--batch-size", "4",
                      "--output", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["real_gradient_updates"] == 6
    assert report["actor_parameters_changed"]
    config = json.loads((out / "config.json").read_text())
    assert config["warmup_sampling"] == "initialized-policy-plus-noise"


@pytest.mark.parametrize("algorithm", ["ddpg", "td3"])
def test_speed_cli_updates_and_resume(tmp_path, algorithm):
    settings = ["--algorithm", algorithm,
                "--reward-version", "speed-yaw-v1", "--action-limit", "1",
                "--desired-velocity", "1.5", "0", "--total-steps", "18", "--max-steps", "6",
                "--noise-sigma", "0.01", "--warmup-steps", "12", "--batch-size", "4",
                "--save-every", "1"]
    full, stopped, resumed = [tmp_path / name for name in ("full", "stopped", "resumed")]
    assert main(argv=[*settings, "--output", str(full)]) == 0
    assert main(argv=[*settings, "--stop-after-episodes", "1", "--output", str(stopped)]) == 0
    assert main(argv=["--resume", str(stopped / "training_latest.pt"),
                      "--output", str(resumed)]) == 0
    reports = [json.loads((p / "report.json").read_text()) for p in (full, resumed)]
    assert reports[0]["episodes"] == reports[1]["episodes"]
    assert reports[0]["real_gradient_updates"] == 6
    assert reports[0]["actor_parameters_changed"]
    snapshots = [torch.load(p / "checkpoint.pt", weights_only=True) for p in (full, resumed)]
    cls = DDPGAgent if algorithm == "ddpg" else TD3Agent
    for name in cls.network_names:
        for key, value in snapshots[0][name].items():
            torch.testing.assert_close(value, snapshots[1][name][key], rtol=0, atol=0)
    assert main(evaluate=True, argv=["--checkpoint", str(full / "checkpoint.pt"),
                                     "--max-steps", "6", "--episodes", "1", "--output",
                                     str(tmp_path / "evaluation")]) == 0


@pytest.mark.parametrize("cls", [DDPGAgent, TD3Agent, SACAgent])
@pytest.mark.parametrize("inputs, actions, layout", [(4, 2, None), (67, 6, "combined-v1")])
def test_bounded_ppo_transfer_rejected(tmp_path, cls, inputs, actions, layout):
    """Reject the retired two- and six-action transfer paths."""
    torch.manual_seed(71)
    skip = dict(observations=[64, 65] if layout else [0, 1], actions=[0])
    source = PPOAgent(inputs, [16, 8], actions, 1., action_transform="bounded-mean-v1",
                      feature_skip=skip)
    source.config["task"] = dict(reward_version="speed-yaw-v1", reference="alip",
                                  action_repeat=40, control_config={"unchanged": True})
    if layout:
        source.config["task"]["action_layout"] = layout
    with torch.no_grad():
        source.actor.feature_skip.copy_(torch.tensor([[1.2, .3]]))
    path = tmp_path / "ppo.pt"
    source.save_checkpoint(path)
    target = cls(1e-6, 1e-4, .999, inputs, [16, 8], actions, 8, .005, "cpu", action_limit=1.,
                 actor_backbone="tanh-mlp", feature_skip=skip)
    with pytest.raises(ValueError, match="same algorithm"):
        initialize_speed_actor(path, target, source.config["task"])


@pytest.mark.parametrize("cls", [DDPGAgent, TD3Agent, SACAgent])
def test_critic_warmup_updates_targets_without_moving_actor_then_allows_learning(cls):
    torch.manual_seed(73)
    agent = cls(1e-4, 1e-4, .99, 4, [8, 8], 2, 4, .01, "cpu", action_limit=1.,
                actor_backbone="tanh-mlp")
    rng = np.random.default_rng(73)
    for _ in range(16):
        state, following = rng.normal(size=(2, 4))
        agent.remember(state, rng.uniform(-.5, .5, 2), 1., following, False)
    before = {name: deepcopy(getattr(agent, name).state_dict()) for name in agent.network_names}
    for _ in range(4):
        assert not agent.learn(update_actor=False)["actor_updated"]
    for name in ("actor", "target_actor") if cls is not SACAgent else ("actor",):
        for key, value in before[name].items():
            torch.testing.assert_close(getattr(agent, name).state_dict()[key], value,
                                       rtol=0, atol=0)
    for name in agent.network_names:
        if "critic" in name:
            assert any(not torch.equal(v, getattr(agent, name).state_dict()[k])
                       for k, v in before[name].items())
    assert not agent.actor.optimizer.state
    agent.learn()
    assert agent.learn()["actor_updated"]
    assert any(not torch.equal(v, agent.actor.state_dict()[k])
               for k, v in before["actor"].items())


@pytest.fixture
def speed_task():
    env = LocomotionEnv(reward_version="speed-v1", task_mode="velocity", action_limit=1,
                        desired_velocity=[1, 0])
    task = dict(reward_version="speed-v1", reference="alip", action_repeat=40,
                control_config=env.control_config, path_feedback=env.path_feedback)
    return task


@pytest.mark.parametrize("algorithm", ["ddpg", "td3", "sac"])
def test_initialized_warmup_and_resume_match_real_training(tmp_path, speed_task, algorithm):
    """Resume initialized warmup exactly using the learner's own actor family."""
    cls = {"ddpg": DDPGAgent, "td3": TD3Agent, "sac": SACAgent}[algorithm]
    parent = cls(1e-6, 1e-4, .999, 64, [128, 64], 3, 8, .005, "cpu", action_limit=1,
                 feature_skip=dict(observations=[61, 62], actions=[0, 1]))
    parent.config["task"] = speed_task
    with torch.no_grad():
        parent.actor.mu.weight.zero_()
        parent.actor.mu.bias.copy_(torch.tensor([0., 0., np.arctanh(.625)]))
        parent.actor.feature_skip.copy_(torch.tensor([[1.8, .34], [-.19, -.83]]))
    source = tmp_path / "parent.pt"
    parent.save_checkpoint(source)
    settings = ["--algorithm", algorithm, "--reward-version", "speed-v1", "--action-limit", "1",
                "--desired-velocity", "1", "0", "--initialize-from", str(source),
                "--noise-sigma", "0", "--total-steps", "18", "--max-steps", "6",
                "--warmup-steps", "12", "--batch-size", "4", "--save-every", "1"]
    full, stopped, resumed = [tmp_path / name for name in ("full", "stopped", "resumed")]
    assert main(argv=[*settings, "--output", str(full)]) == 0
    assert main(argv=[*settings, "--stop-after-episodes", "1", "--output", str(stopped)]) == 0
    assert main(argv=["--resume", str(stopped / "training_latest.pt"),
                      "--output", str(resumed)]) == 0
    reports = [json.loads((p / "report.json").read_text()) for p in (full, resumed)]
    assert reports[0]["episodes"] == reports[1]["episodes"]
    assert reports[0]["real_gradient_updates"] == 6 and reports[0]["actor_parameters_changed"]
    first = reports[0]["episodes"][0]
    if algorithm != "sac":
        assert first["forward_command_correction_m_s"] == pytest.approx(.5)
    snapshots = [torch.load(p / "checkpoint.pt", weights_only=True) for p in (full, resumed)]
    for name in cls.network_names:
        for key, value in snapshots[0][name].items():
            torch.testing.assert_close(value, snapshots[1][name][key], rtol=0, atol=0)
    initial = torch.load(full / "initial_policy.pt", weights_only=True)
    assert not torch.equal(initial["actor"]["feature_skip"], snapshots[0]["actor"]["feature_skip"])


@pytest.mark.parametrize("cls", [DDPGAgent, TD3Agent, SACAgent])
def test_same_algorithm_transfer_preserves_learned_means(tmp_path, speed_task, cls):
    task = speed_task
    settings = dict(alpha=1e-6, beta=1e-4, gamma=.999, input_dims=64, fc_dims=[128, 64],
                    n_actions=3, batch_size=8, tau=.005, device="cpu", action_limit=1,
                    feature_skip=dict(observations=[61, 62], actions=[0, 1]))
    source, target = cls(**settings), cls(**settings)
    source.config["task"] = task
    if cls is SACAgent:
        with torch.no_grad():
            source.actor.log_std_head.weight.fill_(.1)
            source.actor.log_std_head.bias.fill_(-1)
    path = tmp_path / "source.pt"
    source.save_checkpoint(path)
    before = deepcopy(target.actor.state_dict())
    critics = {name: deepcopy(getattr(target, name).state_dict())
               for name in target.network_names if "critic" in name}
    assert initialize_speed_actor(path, target, task) == "speed-v1-offpolicy-mean-only-transfer"
    for state in np.random.default_rng(2817).normal(size=(32, 64)).astype(np.float32):
        np.testing.assert_array_equal(source.choose_action(state, 0, True),
                                      target.choose_action(state, 0, True))
    for name, values in critics.items():
        for key, value in values.items():
            torch.testing.assert_close(getattr(target, name).state_dict()[key], value, rtol=0, atol=0)
    for key in before:
        if key.startswith("log_std_head."):
            torch.testing.assert_close(target.actor.state_dict()[key], before[key], rtol=0, atol=0)
    assert not target.actor.optimizer.state and target.memory.count == target.learn_steps == 0
    if hasattr(target, "target_actor"):
        for key, value in target.actor.state_dict().items():
            torch.testing.assert_close(target.target_actor.state_dict()[key], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="matching action and controller"):
        initialize_speed_actor(path, target, {**task, "action_repeat": 20})


@pytest.mark.parametrize("cls", [DDPGAgent, TD3Agent, SACAgent])
def test_action_cost_uses_deterministic_normalized_mean(cls):
    """The added loss uses all squashed channels, including SAC's deterministic mean."""
    agent = cls(1e-4, 1e-4, .99, 4, [8, 8], 2, 4, .01, "cpu", action_limit=.5,
                actor_backbone="tanh-mlp", actor_action_cost=1.)
    state = np.ones(4)
    for _ in range(4):
        agent.remember(state, np.zeros(2), 1., state, False)
    if cls is TD3Agent:
        assert not agent.learn()["actor_updated"]
    with torch.no_grad():
        agent.actor.mean[-1].bias.copy_(torch.tensor([.6, -.4]))
        expected = (agent.actor(torch.ones(4)) / .5).square().mean().item()
    loss = agent.learn()
    assert loss["actor_action_cost"] == pytest.approx(expected)
    assert loss["actor_loss"] == pytest.approx(loss["base_actor_loss"] + expected, abs=1e-6)


@pytest.mark.parametrize("cls", [SACAgent, DDPGAgent, TD3Agent])
def test_retention_normal_rows_and_actor_loss(cls):
    """Only normal rows anchor the mean while the native update uses the full batch."""
    from src.learning.retention import Retention

    settings = dict(flat_schedule=[{"scenarios": [{"desired_velocity": [1, 0]}]}],
                    draws=dict(hold=2, approach=1, recovery=2, terrain=1))
    agent = cls(1e-6, 1e-4, .99, 4, [8, 8], 2, 6, .005, "cpu", action_limit=1.,
                actor_backbone="tanh-mlp", max_size=8)
    sampler = Retention(agent.actor, 8, settings, 6)
    agent.memory.retention = sampler
    for i in range(8):
        state = np.full(4, i % 4, dtype=float)
        agent.remember(state, np.zeros(2), 1., state, i % 4 == 3)
        sampler.index(i, i % 4)
    states, _, _, _, mask = agent.memory.sample(6)
    np.testing.assert_array_equal(states[:, 0], [0, 0, 1, 2, 2, 3])
    np.testing.assert_array_equal(mask, [1, 1, 1, 1, 1, 0])
    tensor = torch.tensor(states, dtype=torch.float32)
    previous = agent.actor(tensor).detach()
    assert all(not p.requires_grad for p in sampler.parent.parameters())
    assert sampler.cost(tensor, previous, {}).item() == 0
    shifted = previous + torch.tensor([[.1, .2]] * 3 + [[.9, .9]] * 3)
    assert sampler.cost(tensor, shifted, {}).item() == pytest.approx(.05)
    saved = sampler.snapshot()
    sampler.restore(saved, 8)
    warmup = agent.learn(update_actor=False)
    assert not warmup["actor_updated"]
    with torch.no_grad():
        agent.actor.mean[-1].bias.add_(.1)
        expected = sampler.cost(tensor, agent.actor(tensor), {}).item()
    result = agent.learn()
    assert result["retention_cost"] == pytest.approx(expected)
    assert result["actor_loss"] == pytest.approx(result["base_actor_loss"] + expected, abs=1e-6)
    assert ("pre_tanh_std_0" in result) == (cls is SACAgent)
    torch.testing.assert_close(previous, sampler.parent(tensor), atol=0, rtol=0)
