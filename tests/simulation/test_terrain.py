"""Real-model terrain geometry, task versioning and curriculum contracts."""

import json

import mujoco
import numpy as np
import pytest

from src.learning.curriculum import scheduled_task, validate_schedule
from src.learning.env import LocomotionEnv
from src.simulation.contacts import ExitPlane
from src.simulation.terrain import Terrain


def test_exit_uses_post_step_toes_without_refreshing_live_kinematics():
    """A trailing toe can cross or return during one Euler step while the pelvis stays clear."""
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".0005" gravity="0 0 0"/><worldbody>
          <body><joint type="slide" axis="1 0 0"/>
            <geom type="sphere" size=".01"/>
            <body name="left-toe-roll" pos="-.1 0 0"/>
            <body name="right-toe-roll" pos="-.2 0 0"/>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    plane = ExitPlane(model, 1.)
    toe = model.body("right-toe-roll").id
    for speed in (1., -1.):
        data.qpos[0] = 1.2 - .00025 * speed
        data.qvel[0] = speed
        mujoco.mj_step(model, data)
        before = data.xpos.copy()
        assert (before[toe, 0] > 1.) != (speed > 0)
        assert plane.cleared(data) == (speed > 0)
        np.testing.assert_array_equal(data.xpos, before)


def test_v4_path_feedback_uses_world_units_signs_and_saved_bounds():
    env = LocomotionEnv(task_mode="velocity", reward_version="terrain-v4")
    env.reset()
    assert env.gait.controller.world_velocity_commands
    env.physics.d.qpos[1] += 0.1
    env.filtered_velocity[1] = 0.02
    mujoco.mj_forward(env.physics.m, env.physics.d)
    env._reference()
    assert env.reference_velocity[1] == pytest.approx(-0.07)
    env.filtered_velocity[1] = 1.0
    env._reference()
    assert env.reference_velocity[1] == -0.15
    env.reset()
    np.testing.assert_array_equal(env.reference_velocity, env.desired_velocity)
    assert env.gait.controller.world_velocity_commands
    with pytest.raises(ValueError, match="requires terrain-v4"):
        LocomotionEnv(path_feedback=dict(position_gain=0.6))


def test_frozen_flat_policy_fall_guard_uses_collision_ground(monkeypatch):
    terrain = Terrain(dict(kind="bars", height=.2, seed=89))
    monkeypatch.setattr("src.simulation.mujoco.Terrain", lambda _: terrain)
    env = LocomotionEnv(task_mode="velocity")
    env.reset()
    x, y, _, _, height = terrain.boxes[0]
    env.physics.d.qpos[:3] = (x, y, height + 1.15)
    env.physics.d.qpos[3:7] = (1., 0., 0., 0.)
    assert env.physics.d.qpos[2] > 1.2 and not env.terrain_task
    assert env._reason() is None
    env.physics.d.qpos[2] = height + .79
    assert env._reason() == "fall"


def test_terrain_actor_transfer_keeps_new_critic_optimizer_and_counters(tmp_path):
    import torch
    from src.learning.checkpoint import initialize_terrain_actor
    from src.learning.ppo import PPOAgent

    torch.set_num_threads(1)
    torch.manual_seed(91)
    source = PPOAgent(79, [8, 8], 6, 0.04)
    source.config["task"] = dict(
        reward_version="terrain-v4", reference="alip", action_repeat=40, action_limit=0.04
    )
    source.learn_steps = 100
    path = tmp_path / "source.pt"
    source.save_checkpoint(path)
    target = PPOAgent(
        79, [8, 8], 6, 0.04, update_version="ppo-robust-v2", value_updates="independent"
    )
    critic_before = {key: value.clone() for key, value in target.critic.state_dict().items()}
    task = {**source.config["task"], "reward_version": "terrain-v4"}
    initialize_terrain_actor(path, target, task)
    assert target.learn_steps == 0 and not target.optimizer.state and not target.rollout
    for key, value in source.actor.state_dict().items():
        torch.testing.assert_close(target.actor.state_dict()[key], value, rtol=0, atol=0)
    for key, value in critic_before.items():
        torch.testing.assert_close(target.critic.state_dict()[key], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="terrain-v4 PPO policy"):
        initialize_terrain_actor(path, target, {**task, "reward_version": "filtered-v2"})


@pytest.mark.parametrize("kind", ["bars", "rough"])
def test_height_map_matches_real_collision_surfaces(kind):
    env = LocomotionEnv(
        task_mode="velocity",
        reward_version="terrain-v4",
        terrain_config=dict(kind=kind, height=0.03, seed=97),
    )
    env.reset()
    terrain = env.physics.terrain
    points = np.vstack((terrain.boxes[:, :2], [[0, 0], [4, 0], [1, 2]]))
    groups = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
    for point, height in zip(points, terrain.height(points)):
        distance = mujoco.mj_ray(
            env.physics.m,
            env.physics.d,
            np.r_[point, 1.0],
            np.array([0.0, 0.0, -1.0]),
            groups,
            True,
            -1,
            np.array([-1], dtype=np.int32),
        )
        assert (1 - distance if distance >= 0 else 0) == pytest.approx(height, abs=1e-12)
    np.testing.assert_array_equal(terrain.boxes, Terrain(terrain.config).boxes)
    assert not np.array_equal(terrain.boxes, Terrain({**terrain.config, "seed": 98}).boxes)


def test_terrain_action_and_observation_contract():
    terrain = LocomotionEnv(
        task_mode="velocity", reward_version="terrain-v4", max_steps=30, seed=29
    )
    state = terrain.reset()
    assert state.shape == (79,) and terrain.action_dim == 6
    for _ in range(30):
        terrain.step(np.zeros(6))
    assert terrain.last_info["truncated"] and not terrain.last_info["terminated"]
    with pytest.raises(ValueError, match="Terrain requires"):
        LocomotionEnv(terrain_config=dict(kind="bars", height=0.02))
    terrain.reset()
    with pytest.raises(ValueError, match="6 bounded"):
        terrain.step(np.zeros(4))


def test_curriculum_is_budget_based_and_scenario_contract_is_fixed():
    schedule = [
        dict(until_fraction=0.25, scenarios=[dict(desired_velocity=[0.1, 0])]),
        dict(until_fraction=1, scenarios=[dict(desired_velocity=[0.2, 0])]),
    ]
    validate_schedule(schedule)
    task = dict(seed=43, reward_version="terrain-v4", action_limit=0.04)
    assert scheduled_task(task, schedule, 0.24, 3)["desired_velocity"] == [0.1, 0]
    chosen = scheduled_task(task, schedule, 0.25, 4)
    assert chosen["desired_velocity"] == [0.2, 0] and chosen["seed"] == 4079
    assert chosen == scheduled_task(task, json.loads(json.dumps(schedule)), 0.25, 4)
    with pytest.raises(ValueError, match="Scenarios may only"):
        validate_schedule([dict(until_fraction=1, scenarios=[dict(action_limit=0.1)])])


def test_robust_ppo_retains_critic_updates_and_serializes_adaptive_rate(tmp_path):
    import torch
    from src.learning.ppo import PPOAgent

    torch.set_num_threads(1)
    torch.manual_seed(67)
    agent = PPOAgent(
        4,
        [16, 8],
        2,
        0.04,
        alpha=0.01,
        target_kl=1e-6,
        batch_size=8,
        epochs=3,
        update_version="ppo-robust-v2",
        value_updates="independent",
    )
    rng = np.random.default_rng(67)
    for _ in range(32):
        state = rng.normal(size=4)
        _, latent, logp, value = agent.act(state)
        agent.remember(state, latent, logp, value, 2.0, 0.0, True, True)
    metrics = agent.learn()
    assert metrics["critic_updates"] == 12
    assert 0 < metrics["actor_updates"] < metrics["critic_updates"]
    assert metrics["actor_learning_rate"] < 0.01
    path = tmp_path / "ppo.pt"
    agent.save_checkpoint(path)
    restored = PPOAgent(**agent.config)
    restored.load_checkpoint(path)
    assert restored.optimizer.param_groups[0]["lr"] == metrics["actor_learning_rate"]
    np.testing.assert_array_equal(
        agent.choose_action(np.zeros(4)), restored.choose_action(np.zeros(4))
    )


def test_benchmark_matches_terrain_and_rejects_used_layout_seed(tmp_path):
    import torch
    from src.commands.benchmark import main
    from src.learning.ppo import PPOAgent

    env = LocomotionEnv(task_mode="velocity", reward_version="terrain-v4", max_steps=3)
    task = dict(
        reference="alip",
        task_mode="velocity",
        reward_version="terrain-v4",
        goal=0.3,
        max_steps=3,
        action_repeat=40,
        action_limit=0.02,
        desired_velocity=[0.2, 0],
        initial_velocity_noise=0.02,
        control_config=env.control_config,
        seed=43,
    )
    agent = PPOAgent(79, [8, 8], 6, 0.02)
    agent.config["task"] = task
    checkpoint = tmp_path / "policy.pt"
    agent.save_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    saved["training_protocol"] = dict(
        validation_seeds=[71],
        validation_scenarios=[dict(terrain_config=dict(kind="rough", height=0.01, seed=79))],
    )
    torch.save(saved, checkpoint)
    scenario = tmp_path / "scenario.json"
    output = tmp_path / "benchmark"
    args = [
        "--checkpoint",
        "ppo",
        str(checkpoint),
        "--seeds",
        "83",
        "--episodes",
        "1",
        "--scenario",
        str(scenario),
        "--output",
        str(output),
    ]
    used = dict(kind="rough", height=0.01, seed=79)
    ramp = dict(kind="slope", angle_deg=2., length=2., plateau=.8, descend=True)
    for course in (used, dict(kind="mixed", start=7., width=2., gap=.8, parts=[used, ramp])):
        scenario.write_text(json.dumps(dict(terrain_config=course)))
        with pytest.raises(SystemExit):
            main(args)
        assert not output.exists()
    scenario.write_text(json.dumps(dict(terrain_config=dict(kind="rough", height=0.01, seed=89))))
    assert main(args) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["task"]["terrain_config"]["seed"] == 89
    for name in ("reference", "ppo"):
        row = json.loads((output / f"{name}-seed83/report.json").read_text())["episodes"][0]
        assert row["terrain"]["seed"] == 89
        assert row["steps"] == 3 and not row["terrain_end_crossed"]


def test_layout_seeds_cover_random_sections_only():
    """Omitted box seeds mean zero; ramps and stairs have no layout to hold out."""
    from src.commands.benchmark import _layout_seeds

    box, ramp = dict(kind="rough", height=.02), dict(kind="slope", angle_deg=2.)
    assert _layout_seeds(box) == {0} and _layout_seeds(ramp) == set()
    parts = [dict(kind="field", seed=5), ramp, box]
    assert _layout_seeds(dict(kind="mixed", parts=parts)) == {0, 5}


def test_benchmark_checks_courses_of_block_trained_policies_and_their_sources(tmp_path, capsys):
    """Only course episodes use a layout; initialization sources add theirs."""
    import torch
    from src.commands.benchmark import _used_courses, main
    from src.paths import ROOT

    scenario = tmp_path / "scenario.json"
    output = tmp_path / "benchmark"
    retained = ROOT / "models/checkpoints/td3.pt"
    saved = torch.load(retained, map_location="cpu", weights_only=True)
    context = dict(settings={}, **saved.pop("training_protocol"))
    snapshot = tmp_path / "training_latest.pt"
    torch.save(dict(saved, training_state=dict(context=context)), snapshot)

    def arguments(checkpoint):
        return ["--checkpoint", "td3", str(checkpoint), "--seeds", "83", "--episodes", "1",
                "--max-steps", "1", "--workers", "2", "--scenario", str(scenario),
                "--output", str(output)]

    rough = dict(kind="rough", height=.02, start=.6)
    mixed = json.loads((ROOT / "configs/terrain/traversal.json").read_text())
    mixed["parts"][0]["seed"] = 42 + 1009 * 51
    mixed.update(kind="mixed", start=7.)
    for checkpoint, course in (
        (retained, dict(rough, seed=42 + 1009 * 290)), (retained, mixed), (snapshot, mixed),
        # Episode 52 belongs only to the independent TD3 parent, before retention begins.
        (retained, dict(rough, seed=42 + 1009 * 52)),
    ):
        scenario.write_text(json.dumps(dict(terrain_config=course)))
        with pytest.raises(SystemExit):
            main(arguments(checkpoint))
        assert "seeds must differ" in capsys.readouterr().err and not output.exists()
    # Episode zero walked on flat ground, so its seed never drew a course.
    scenario.write_text(json.dumps(dict(terrain_config=dict(rough, seed=42))))
    assert main(arguments(retained)) == 0
    for name in ("reference", "td3"):
        config = json.loads((output / f"{name}-seed83/effective_config.json").read_text())
        assert config["terrain"]["seed"] == 42
    context["initialization"]["source"]["path"] = str(tmp_path / "absent.pt")
    courses, missing = _used_courses(dict(saved, training_protocol=context))
    assert courses and missing == [str(tmp_path / "absent.pt")]
    assert json.loads((output / "summary.json").read_text())["terrain_check"]["status"] == "passed"
    output = tmp_path / "unchecked"
    torch.save(dict(saved, training_protocol=context), snapshot)
    assert main(arguments(snapshot)) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "complete"
    assert report["terrain_check"] == dict(status="incomplete", unchecked_sources=missing)
    assert "absent.pt" in (output / "summary.md").read_text()
    assert "absent.pt are unchecked" in capsys.readouterr().err


def test_mixed_course_matches_collision_and_preserves_flat_policy_inputs():
    """Check scheduled proprioception and world heights across all seven loaded sections."""
    from src.learning.baselines import policy_env
    from src.paths import CONFIGS

    course = dict(kind="mixed", start=7., width=2., gap=.8, parts=[
        dict(kind="rough", height=.02, spacing=.3, seed=101),
        dict(kind="slope", angle_deg=2., length=2., plateau=.8, descend=True),
        dict(kind="stairs", rise=.02, tread=.3, steps=4, plateau=.9, descend=True),
    ])
    task = dict(reward_version="speed-yaw-v1", action_limit=1., task_mode="velocity",
                desired_velocity=[1., 0.], seed=101,
                control_config=json.loads((CONFIGS / "training/policy-schedule.json").read_text()))
    env = policy_env(**task, terrain_config=course)
    np.testing.assert_array_equal(env.reset(), policy_env(**task).reset())
    terrain = env.physics.terrain
    assert len(terrain.sections) == 7
    assert terrain.end == pytest.approx(18.5)
    for _, start, end in terrain.sections:
        x = start + .43 * (end - start)
        distance = mujoco.mj_ray(
            env.physics.m, env.physics.d, np.array([x, .01, 1.]), np.array([0., 0., -1.]),
            np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8), 1, -1, np.zeros(1, dtype=np.int32)
        )
        assert 1 - distance == pytest.approx(terrain.height([x, .01]), abs=1e-9)


def test_signed_heightfield_matches_collision_triangles_and_troughs():
    """Paired relief includes below-grade collisions and the same first mixed segment."""
    from src.paths import CONFIGS
    from src.simulation.graded import graded_config
    from src.simulation.mujoco import MujocoSimulation

    settings = json.loads((CONFIGS / "terrain/graded.json").read_text())
    field = Terrain(graded_config(settings, "field", 1, 301, 7.1))
    sim = MujocoSimulation(terrain_config=graded_config(settings, "mixed", 2, 301, 7.1))
    mujoco.mj_forward(sim.m, sim.d)
    np.testing.assert_allclose(sim.terrain.relief.heights, 2 * field.relief.heights)
    points = np.random.default_rng(10).uniform([7.09, -.9], [11.11, .9], (500, 2))
    heights = sim.terrain.height(points)
    assert heights.min() < -.01 and heights.max() > .01
    for (x, y), height in zip(points, heights):
        ray = mujoco.mj_ray(sim.m, sim.d, np.array([x, y, 2.]), np.array([0., 0., -1.]),
                            None, True, -1, np.zeros(1, np.int32))
        assert 2 - ray == pytest.approx(height, abs=1e-6)


def test_signed_lane_rays_and_seams(tmp_path):
    """Sample both triangles of one asymmetric cell and reject invalid lanes."""
    from src.simulation.mujoco import MujocoSimulation
    from src.simulation.terrain import read_terrain

    data = tmp_path / "lane.npy"
    lane = tmp_path / "lane.json"
    lane.write_text(json.dumps(dict(kind="heightfield", file=data.name, grid=.5, start=7)))
    config = read_terrain(lane)
    np.save(data, [[0., .03, -.02, 0], [0., -.01, .01, 0], [0., .02, -.03, 0]])
    sim = MujocoSimulation(terrain_config=config)
    mujoco.mj_forward(sim.m, sim.d)
    assert sim.terrain.sections == [("heightfield", 7, 8.5)]
    from src.walking import make_walker, method_config

    task = dict(desired_velocity=[3., 0.], max_steps=3300, action_repeat=40,
                terrain_config=config, seed=42)
    env, _ = make_walker(method_config("alip-mpc"), task)
    floor = env.physics.m.geom("exit_floor")
    assert floor.pos[0] + floor.size[0] >= 3. * 66.
    for x, y, height in [(7.9, -.4, -.004), (7.6, -.1, .002)]:
        ray = mujoco.mj_ray(sim.m, sim.d, np.array([x, y, 2.]), np.array([0., 0., -1.]),
                            np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8), 1, -1,
                            np.zeros(1, dtype=np.int32))
        assert sim.terrain.height([x, y]) == pytest.approx(height, abs=1e-6)
        assert 2 - ray == pytest.approx(height, abs=1e-6)
    for invalid in (np.zeros((3, 4)), np.ones((2, 3)), [[0, np.inf, 0]] * 2,
                    [[0, 1j, 0]] * 2, [[0, 1, 0]], np.zeros((2, 3, 1))):
        np.save(data, invalid)
        with pytest.raises(ValueError):
            Terrain(config)
