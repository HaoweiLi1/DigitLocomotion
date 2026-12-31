"""A model variation changes the simulated mass, payload and ground friction as a task setting."""

import json

import numpy as np
import pytest

from src.commands.benchmark import _variation_arguments
from src.experiments import variation_fields
from src.learning.baselines import (
    baseline_policy, make_baseline, original_controller_settings, policy_env,
)
from src.learning.curriculum import scenario_task
from src.learning.rollout import run_episode
from src.paths import CONFIGS
from src.walking import method_config
from src.simulation.mujoco import MujocoSimulation, shared_flat_models

NOMINAL = dict(mass_scale=1., payload_kg=0., friction=None)


def load(name):
    return json.loads((CONFIGS / f"training/{name}.json").read_text())


def test_variation_edits_a_private_model_and_leaves_the_shared_model_unchanged():
    with shared_flat_models():
        nominal = MujocoSimulation()
        saved = {name: getattr(nominal.m, name).copy()
                 for name in ("body_mass", "body_inertia", "body_subtreemass", "geom_friction")}
        default = MujocoSimulation(variation={})
        varied = MujocoSimulation(variation=dict(mass_scale=1.2, payload_kg=5, friction=.4))
        later = MujocoSimulation()
    assert nominal.variation is None and default.variation == NOMINAL
    assert varied.variation == dict(mass_scale=1.2, payload_kg=5., friction=.4)
    assert default.m is nominal.m and later.m is nominal.m and varied.m is not nominal.m
    for name, value in saved.items():
        np.testing.assert_array_equal(getattr(nominal.m, name), value)
    base, ground = varied.m.body("base").id, varied.m.geom("ground").id
    payload = np.zeros(varied.m.nbody)
    payload[base] = 5.
    np.testing.assert_allclose(varied.m.body_mass, 1.2 * saved["body_mass"] + payload, rtol=1e-14)
    np.testing.assert_allclose(varied.m.body_inertia, 1.2 * saved["body_inertia"], rtol=1e-14)
    total = 1.2 * saved["body_mass"].sum() + 5.
    assert varied.m.body_mass.sum() == pytest.approx(total, rel=1e-12)
    assert varied.m.body_subtreemass[base] == pytest.approx(total, rel=1e-12)
    expected = saved["geom_friction"].copy()
    expected[ground, 0] = .4
    np.testing.assert_array_equal(varied.m.geom_friction, expected)
    np.testing.assert_array_equal(varied.d.qpos, varied.m.qpos0)
    varied.initialize()
    for _ in range(5):
        varied.step_passive()
    assert varied.d.time == pytest.approx(5 * varied.m.opt.timestep)


def test_friction_covers_terrain_boxes_and_payload_alone_keeps_the_other_bodies():
    terrain = dict(kind="bars", height=.05)
    nominal = MujocoSimulation(terrain_config=terrain)
    nominal_mass, nominal_inertia = nominal.m.body_mass.copy(), nominal.m.body_inertia.copy()
    del nominal
    varied = MujocoSimulation(terrain_config=terrain, variation=dict(payload_kg=7.5, friction=.3))
    surfaces = np.flatnonzero(varied.m.geom_group == 5)
    assert len(surfaces) == len(varied.terrain.boxes) > 0
    assert set(varied.m.geom_friction[surfaces, 0]) == {.3}
    assert varied.m.geom_friction[varied.m.geom("ground").id, 0] == .3
    change = varied.m.body_mass - nominal_mass
    assert change[varied.m.body("base").id] == pytest.approx(7.5)
    assert np.count_nonzero(change) == 1
    np.testing.assert_array_equal(varied.m.body_inertia, nominal_inertia)


@pytest.mark.parametrize("variation, message", [
    (dict(mass=1.2), "Unknown model variation field: mass"),
    (dict(mass_scale="1.2"), "must be numbers"),
    (dict(payload_kg=None), "must be numbers"),
    (dict(mass_scale=.49), "mass_scale in"),
    (dict(mass_scale=2.01), "mass_scale in"),
    (dict(mass_scale=float("nan")), "mass_scale in"),
    (dict(payload_kg=-.1), "payload_kg in"),
    (dict(payload_kg=30.1), "payload_kg in"),
    (dict(friction=0.), "friction in"),
    (dict(friction=2.1), "friction in"),
    (dict(friction=float("inf")), "friction in"),
])
def test_unknown_and_out_of_range_fields_are_rejected_before_the_model_loads(variation, message):
    with pytest.raises(ValueError, match=message):
        MujocoSimulation(xml_filename="models/digit/absent.xml", variation=variation)


def test_controller_and_policy_tasks_record_the_variation_and_total_mass():
    control = load("policy-schedule")
    control["speed_schedule"].update(settle_s=.02, acceleration_m_s2=40.)
    policy_task = dict(reference="alip", task_mode="velocity", reward_version="speed-yaw-v1",
                       action_limit=1., desired_velocity=[2., 0.], control_config=control,
                       seed=101, max_steps=3)
    with shared_flat_models():
        nominal = policy_env(**policy_task)
        loaded = make_baseline(
            "pdpi", control_config=method_config("alip-pdpi", "demo")["control"],
            feedback_config=method_config("alip-pdpi", "demo")["feedback"], seed=1, max_steps=5,
            desired_velocity=[1.5, 0.], model_variation={"payload_kg": 5},
        )
        heavy = make_baseline(
            "alip-straight", control_config=method_config("alip-fb", "demo")["control"],
            tracking_config=method_config("alip-fb", "demo")["feedback"], seed=1, max_steps=1,
            desired_velocity=[1.5, 0.], model_variation={"mass_scale": 1.1},
        )
        slippery = policy_env(**scenario_task(policy_task, {"model_variation": {"friction": .5}}))
    mass = nominal.mass_kg
    effective = nominal.effective_configuration()
    assert effective["model_variation"] is None and effective["total_mass_kg"] == mass
    effective = json.loads(json.dumps(loaded.effective_configuration()))
    assert effective["model_variation"] == {**NOMINAL, "payload_kg": 5.}
    assert effective["total_mass_kg"] == loaded.mass_kg == pytest.approx(mass + 5.)
    effective = heavy.effective_configuration()
    assert effective["model_variation"] == {**NOMINAL, "mass_scale": 1.1}
    assert effective["total_mass_kg"] == pytest.approx(1.1 * mass)
    effective = slippery.effective_configuration()
    assert effective["model_variation"] == {**NOMINAL, "friction": .5}
    assert effective["total_mass_kg"] == mass
    assert slippery.physics.m.geom_friction[slippery.physics.m.geom("ground").id, 0] == .5
    assert "model_variation" not in policy_task
    result = run_episode(loaded, baseline_policy(loaded))
    assert result["steps"] == 5 and result["truncated"]
    assert run_episode(slippery, lambda state: np.zeros(2))["steps"] == 3


def test_benchmark_scenarios_carry_the_variation_to_every_evaluation_command():
    variation = dict(mass_scale=1.25, payload_kg=2.5, friction=None)
    arguments = _variation_arguments(variation)
    assert arguments == ["--model-variation", "mass_scale=1.25", "payload_kg=2.5"]
    assert variation_fields(arguments[1:]) == dict(mass_scale=1.25, payload_kg=2.5)
    assert _variation_arguments(dict(friction=None)) == []
    task = scenario_task(
        dict(reward_version="speed-v1", max_steps=3000, action_repeat=40,
             desired_velocity=[1, 0], initial_velocity_noise=.02),
        dict(model_variation=variation),
    )
    assert original_controller_settings("alip", task)["model_variation"] == variation
    for entry in ("mass_scale", "mass_scale=1=2", "mass_scale=heavy"):
        with pytest.raises(ValueError):
            variation_fields([entry])


def test_baseline_cli_saves_the_variation(tmp_path):
    from src.commands.baseline import main

    arguments = ["--reference", "mpc", "--seed", "71", "--episodes", "1", "--max-steps", "2"]
    assert main([*arguments, "--model-variation", "payload_kg=5", "friction=0.6",
                 "--output", str(tmp_path / "varied")]) == 0
    task = json.loads((tmp_path / "varied/config.json").read_text())
    assert task["model_variation"] == dict(payload_kg=5., friction=.6)
    report = json.loads((tmp_path / "varied/report.json").read_text())
    assert report["status"] == "complete" and report["task"]["model_variation"] == dict(
        payload_kg=5., friction=.6
    )
    effective = json.loads((tmp_path / "varied/effective_config.json").read_text())
    assert effective["model_variation"] == dict(mass_scale=1., payload_kg=5., friction=.6)
    with pytest.raises(SystemExit):
        main([*arguments, "--model-variation", "payload_kg", "--output", str(tmp_path / "bad")])
    assert not (tmp_path / "bad").exists()


def test_evaluation_cli_saves_the_variation_and_training_does_not_accept_it(tmp_path):
    from src.commands.train import main

    training = [
        "--algorithm", "ppo", "--reward-version", "speed-yaw-v1", "--action-limit", "1",
        "--pd-config", str(CONFIGS / "training/policy-schedule.json"),
        "--desired-velocity", "2.0", "0", "--max-steps", "3", "--total-steps", "4",
        "--rollout-steps", "2", "--batch-size", "2", "--save-every", "1",
    ]
    with pytest.raises(SystemExit):
        main(argv=[*training, "--model-variation", "mass_scale=1.1",
                   "--output", str(tmp_path / "rejected")])
    assert not (tmp_path / "rejected").exists()
    assert main(argv=[*training, "--output", str(tmp_path / "train")]) == 0
    saved = json.loads((tmp_path / "train/config.json").read_text())
    assert "model_variation" not in saved["task"]
    assert main(evaluate=True, argv=[
        "--checkpoint", str(tmp_path / "train/checkpoint.pt"), "--episodes", "1",
        "--max-steps", "3", "--model-variation", "mass_scale=1.1", "payload_kg=4",
        "--output", str(tmp_path / "evaluate"),
    ]) == 0
    config = json.loads((tmp_path / "evaluate/config.json").read_text())
    variation = dict(mass_scale=1.1, payload_kg=4.)
    assert config["task"]["model_variation"] == variation
    assert config["evaluation_overrides"]["model_variation"] == variation
    effective = json.loads((tmp_path / "evaluate/effective_config.json").read_text())
    assert effective["model_variation"] == {**variation, "friction": None}
    trained = json.loads((tmp_path / "train/effective_config.json").read_text())
    assert trained["model_variation"] is None
    assert effective["total_mass_kg"] == pytest.approx(1.1 * trained["total_mass_kg"] + 4.)
    with pytest.raises(SystemExit):
        main(evaluate=True, argv=[
            "--checkpoint", str(tmp_path / "train/checkpoint.pt"), "--episodes", "1",
            "--model-variation", "gravity=2", "--output", str(tmp_path / "unknown"),
        ])
    assert not (tmp_path / "unknown").exists()


def test_friction_covers_the_exit_of_a_height_field():
    """Apply one friction value across the approach, measured surface and exit."""
    from src.commands.traversal import surface_task

    terrain = surface_task("rough-a")["terrain_config"]
    sim = MujocoSimulation(terrain_config=terrain, variation=dict(friction=.4))
    for name in ("ground", "terrain_field", "exit_floor"):
        assert sim.m.geom(name).friction[0] == .4
