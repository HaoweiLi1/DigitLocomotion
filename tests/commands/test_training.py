"""Training workflow, parallel collection and the PPO curriculum."""

import json

import numpy as np
import pytest
import torch

from src.commands.train import main
from src.learning.baselines import policy_env
from src.learning.curriculum import scheduled_task, validate_schedule
from src.learning.ppo import PPOAgent
from src.learning.validation import validate_policy
from src.learning.workers import EnvPool
from src.paths import CONFIGS


def _assert_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_equal(a, b)
    else:
        assert actual == expected


def _report(path):
    return json.loads((path / "report.json").read_text())


def _losses(path):
    return [json.loads(line) for line in (path / "losses.jsonl").read_text().splitlines()]


def test_terrain_curriculum_resume_matches_uninterrupted_training(tmp_path):
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([
        dict(until_fraction=0.5, scenarios=[dict(desired_velocity=[0.1, 0])]),
        dict(until_fraction=1, scenarios=[dict(
            desired_velocity=[0.2, 0], terrain_config=dict(kind="rough", height=0.01, seed=83)
        )]),
    ]))
    settings = [
        "--algorithm", "ppo", "--reward-version", "terrain-v4", "--ppo-update-version",
        "ppo-robust-v2", "--total-steps", "15", "--max-steps", "5", "--rollout-steps", "8",
        "--batch-size", "4", "--epochs", "2", "--save-every", "1", "--training-schedule",
        str(schedule),
    ]
    actor_source = PPOAgent(79, [128, 64], 6, 0.02)
    actor_source.config["task"] = dict(
        reward_version="terrain-v4", reference="alip", action_repeat=40, action_limit=0.02,
    )
    source_path = tmp_path / "source.pt"
    actor_source.save_checkpoint(source_path)
    settings += ["--initialize-from", str(source_path)]
    full, stopped, resumed = [tmp_path / name for name in ("full", "stop", "resume")]
    assert main(argv=[*settings, "--output", str(full)]) == 0
    assert main(argv=[*settings, "--stop-after-episodes", "2", "--output", str(stopped)]) == 0
    assert main(argv=["--resume", str(stopped / "training_latest.pt"),
                      "--output", str(resumed)]) == 0
    assert _report(full)["episodes"] == _report(resumed)["episodes"]
    _assert_equal(torch.load(full / "checkpoint.pt", weights_only=True),
                  torch.load(resumed / "checkpoint.pt", weights_only=True))


@pytest.mark.parametrize("algorithm", ["ddpg", "td3", "ppo", "ppo-horizon"])
def test_validation_and_resume_preserve_training_samples_and_updates(tmp_path, algorithm):
    settings = [
        "--algorithm",
        algorithm.split("-")[0],
        "--episodes",
        "3",
        "--max-steps",
        "5",
        "--warmup-steps",
        "2",
        "--batch-size",
        "2",
        "--rollout-steps",
        "8",
        "--epochs",
        "2",
        "--reward-version",
        "filtered-v2",
        "--save-every",
        "1",
    ]
    validation = ["--validation-every", "7", "--validation-seeds", "101", "103"]
    if algorithm == "ppo-horizon":
        validation += ["--validation-max-steps", "7"]
    plain, continuous, stopped, resumed = [
        tmp_path / x for x in ("plain", "full", "stop", "resume")
    ]
    assert main(argv=[*settings, "--output", str(plain)]) == 0
    assert main(argv=[*settings, *validation, "--output", str(continuous)]) == 0
    assert (
        main(argv=[*settings, *validation, "--stop-after-episodes", "2", "--output", str(stopped)])
        == 0
    )
    stop_report = _report(stopped)
    assert stop_report["status"] == "stopped"
    assert stop_report["global_control_steps"] == 10
    assert stop_report["validation_events"] == 1
    assert (
        main(argv=["--resume", str(stopped / "training_latest.pt"), "--output", str(resumed)]) == 0
    )
    full, resumed_report = _report(continuous), _report(resumed)
    assert full["episodes"] == _report(plain)["episodes"] == resumed_report["episodes"]
    assert full["validation_events"] == resumed_report["validation_events"] == 2
    assert full["real_gradient_updates"] == resumed_report["real_gradient_updates"] > 0
    assert resumed_report["status"] == "complete"
    assert _losses(plain) == _losses(continuous)
    assert _losses(resumed) == [row for row in _losses(continuous) if row["control_step"] >= 10]
    for path in (plain, resumed):
        actual = torch.load(path / "checkpoint.pt", weights_only=True)
        expected = torch.load(continuous / "checkpoint.pt", weights_only=True)
        # Metadata records selection seeds without changing the learned policy or optimizer.
        actual.pop("training_protocol", None)
        expected.pop("training_protocol", None)
        _assert_equal(
            actual,
            expected,
        )
    for filename in ("training_latest.pt", "best.pt"):
        _assert_equal(
            torch.load(resumed / filename, weights_only=True),
            torch.load(continuous / filename, weights_only=True),
        )
    best = torch.load(resumed / "best.pt", weights_only=True)
    assert best["selection"]["validation_seeds"] == [101, 103]
    assert best["selection"]["selection_rule"] == "completion-duration-v2"
    assert best["training_protocol"]["selection_rule"] == "completion-duration-v2"
    if algorithm == "ppo-horizon":
        events = [json.loads(line) for line in
                  (continuous / "validation.jsonl").read_text().splitlines()]
        assert all(row["steps"] == 7 for event in events for row in event["episodes"])
        assert all(row["steps"] == 5 for row in full["episodes"])
        assert best["config"]["task"]["max_steps"] == 5
        assert best["selection"]["validation_max_steps"] == 7
        assert best["training_protocol"]["validation_max_steps"] == 7
        for horizon in ("0", "7"):
            with pytest.raises(SystemExit):
                main(argv=["--validation-max-steps", horizon, "--output", str(tmp_path / "bad")])
    assert (resumed / "provenance.json").is_file()


def test_resume_without_rule_version_retains_legacy_selection(tmp_path):
    stopped, resumed = tmp_path / "stop", tmp_path / "resume"
    assert main(argv=[
        "--algorithm", "ppo", "--episodes", "2", "--max-steps", "5",
        "--validation-every", "7", "--save-every", "1", "--stop-after-episodes", "1",
        "--output", str(stopped),
    ]) == 0
    path = stopped / "training_latest.pt"
    snapshot = torch.load(path, weights_only=True)
    snapshot["training_state"]["context"]["settings"].pop("selection_rule")
    torch.save(snapshot, path)
    assert main(argv=["--resume", str(path), "--output", str(resumed)]) == 0
    assert _report(resumed)["selection_rule"] == "completion-tracking-v1"
    best = torch.load(resumed / "best.pt", weights_only=True)
    assert best["selection"]["selection_rule"] == "completion-tracking-v1"
    settings = torch.load(resumed / "training_latest.pt", weights_only=True)["training_state"][
        "context"
    ]["settings"]
    assert settings["selection_rule"] == "completion-tracking-v1"
    with pytest.raises(SystemExit):
        main(argv=["--resume", str(path), "--selection-rule", "completion-duration-v2",
                   "--output", str(tmp_path / "override")])


def test_step_budget_resume_uses_last_real_episode_boundary(tmp_path):
    output, resumed = tmp_path / "budget", tmp_path / "continued"
    assert (
        main(
            argv=[
                "--algorithm",
                "ppo",
                "--total-steps",
                "7",
                "--max-steps",
                "5",
                "--rollout-steps",
                "8",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--save-every",
                "1",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = _report(output)
    assert report["global_control_steps"] == 7
    assert report["episodes"][-1]["termination_reason"] == "training_budget"
    snapshot = torch.load(output / "training_latest.pt", weights_only=True)
    assert snapshot["training_state"]["context"]["total_decisions"] == 5
    assert len(snapshot["training_state"]["sampling"]["transitions"]) == 5
    assert (
        main(argv=["--resume", str(output / "training_latest.pt"), "--output", str(resumed)]) == 0
    )
    assert _report(resumed)["episodes"] == report["episodes"]
    _assert_equal(
        torch.load(output / "checkpoint.pt", weights_only=True),
        torch.load(resumed / "checkpoint.pt", weights_only=True),
    )
    with pytest.raises(SystemExit) as error:
        main(
            argv=[
                "--resume",
                str(output / "training_latest.pt"),
                "--seed",
                "999",
                "--output",
                str(tmp_path / "changed-settings"),
            ]
        )
    assert error.value.code == 2
    assert not (tmp_path / "changed-settings").exists()


def task(**changes):
    control = json.loads((CONFIGS / "training/policy-schedule.json").read_text())
    return {**dict(reference="alip", task_mode="velocity", reward_version="speed-yaw-v1",
                   action_limit=1., desired_velocity=[2., 0.], initial_velocity_noise=.02,
                   max_steps=3, control_config=control, seed=5), **changes}


def test_pool_workers_reproduce_local_episodes_and_report_failures():
    pool = EnvPool(2)
    try:
        tasks = {0: task(), 1: task(seed=6, desired_velocity=[1.5, 0.])}
        states = pool.reset(tasks)
        for index, case in tasks.items():
            env = policy_env(**case)
            np.testing.assert_array_equal(states[index], env.reset())
            action = np.array([.25, -.5])
            state, reward, done, info = pool.step({index: action})[index]
            expected = env.step(action)
            np.testing.assert_array_equal(state, expected[0])
            assert (reward, done, info) == (expected[1], expected[2], env.last_info)
        # A reset without a task continues the same environment's start sequence.
        np.testing.assert_array_equal(pool.reset({1: None})[1], env.reset())
        with pytest.raises(RuntimeError, match="worker 1 failed: ValueError"):
            pool.step({1: np.array([2., 0.])})
        pool.processes[1].join(timeout=10)
        assert not pool.processes[1].is_alive()
    finally:
        pool.close()
    assert all(not process.is_alive() for process in pool.processes)
    with pytest.raises(ValueError, match="at least one worker"):
        EnvPool(0)


def test_compiled_model_is_shared_only_inside_the_sharing_block():
    from src.simulation import mujoco as simulation

    with simulation.shared_flat_models():
        first, second = simulation.MujocoSimulation(), simulation.MujocoSimulation()
        assert first.m is second.m and first.d is not second.d
        boxes = dict(kind="bars", height=.02, seed=1)
        assert simulation.MujocoSimulation(terrain_config=boxes).m is not first.m
    assert simulation._FLAT_MODELS is None
    assert simulation.MujocoSimulation().m is not first.m
    pool = EnvPool(1)
    pool.close()
    assert simulation._FLAT_MODELS is None


def test_pooled_validation_matches_serial_validation():
    agent = PPOAgent(64, [8], 2, 1., initial_std=.06, action_transform="bounded-mean-v1")
    scenarios = [{"desired_velocity": [1., 0.]}, {"desired_velocity": [3., 0.]}]
    serial = validate_policy(agent, task(), [11, 12], episodes=2, scenarios=scenarios)
    pool = EnvPool(3)
    try:
        pooled = validate_policy(agent, task(), [11, 12], episodes=2, scenarios=scenarios,
                                 pool=pool)
    finally:
        pool.close()
    assert pooled == serial
    assert [row["command_target_m_s"] for row in pooled["episodes"]] == [1., 1., 3., 3.] * 2


def test_parallel_ppo_training_spends_the_exact_budget_across_seeded_episodes(tmp_path):
    from src.commands.train import main

    output = tmp_path / "train"
    assert main(argv=[
        "--algorithm", "ppo", "--reward-version", "speed-yaw-v1", "--action-limit", "1",
        "--pd-config", str(CONFIGS / "training/policy-schedule.json"),
        "--desired-velocity", "2.0", "0", "--max-steps", "4", "--total-steps", "19",
        "--training-schedule", str(CONFIGS / "training/curriculum-schedule.json"),
        "--rollout-steps", "6", "--batch-size", "3", "--save-every", "2", "--parallel-envs", "3",
        "--initial-action-std", "0.4", "0.03",
        "--validation-every", "9", "--validation-seeds", "101", "--validation-max-steps", "2",
        "--validation-scenarios", str(CONFIGS / "training/validation-schedule.json"),
        "--output", str(output),
    ]) == 0
    report = json.loads((output / "report.json").read_text())
    episodes = report["episodes"]
    assert report["completed"] and report["global_control_steps"] == 19
    assert sum(row["steps"] for row in episodes) == 19
    assert report["actor_parameters_changed"] and report["real_gradient_updates"] > 0
    assert report["validation_events"] == 3 and (output / "best.pt").exists()
    assert not (output / "training_latest.pt").exists()
    seeds = [row["scenario_task"]["seed"] for row in episodes]
    assert sorted(seeds) == [7 + 1009 * n for n in range(len(episodes))]
    # Running episodes count at their planned length, so the first three commands differ.
    first = [row["scenario_task"]["desired_velocity"][0] for row in episodes if row["episode"] < 3]
    assert len(set(first)) == 3
    full = [row for row in episodes if row["termination_reason"] == "time_limit"]
    assert full and all(row["steps"] == 4 for row in full)
    assert {row["termination_reason"] for row in episodes} == {"time_limit", "training_budget"}
    losses = [json.loads(x) for x in (output / "losses.jsonl").read_text().splitlines()]
    assert [x["control_step"] for x in losses] == [6, 12, 18, 19]
    config = json.loads((output / "config.json").read_text())
    assert config["parallel_envs"] == 3 and not config["resume_supported"]
    assert config["agent"]["initial_std"] == [.4, .03]
    from src.learning.policies import load_frozen_policy

    actor = load_frozen_policy(output / "best.pt").agent.actor
    assert actor.log_std.exp().tolist() == pytest.approx([.4, .03], rel=.2)
    with pytest.raises(ValueError, match="Invalid PPO policy configuration"):
        PPOAgent(64, [8], 2, 1., initial_std=[.1, .1, .1])


def test_parallel_environments_reject_unsupported_training_modes(tmp_path, capsys):
    from src.commands.train import main

    common = ["--reward-version", "speed-yaw-v1", "--action-limit", "1", "--parallel-envs", "2",
              "--pd-config", str(CONFIGS / "training/policy-schedule.json"),
              "--desired-velocity", "2.0", "0", "--output", str(tmp_path / "run")]
    for extra in (["--algorithm", "ddpg", "--total-steps", "4"], ["--algorithm", "ppo"]):
        with pytest.raises(SystemExit):
            main(argv=common + extra)
        assert "Parallel environments support headless PPO" in capsys.readouterr().err


def test_short_failed_episodes_do_not_starve_high_speed_samples():
    schedule = [dict(until_fraction=1, decision_weights=[1, 3], scenarios=[
        dict(desired_velocity=[1.0, 0]), dict(desired_velocity=[1.5, 0]),
    ])]
    validate_schedule(schedule)
    records, counts = [], {1.0: 0, 1.5: 0}
    for episode in range(200):
        task = scheduled_task(dict(seed=7), schedule, 0, episode, records)
        speed = task["desired_velocity"][0]
        steps = 3000 if speed == 1.0 else 500
        records.append(dict(scenario_task=task, steps=steps))
        counts[speed] += steps
    assert abs(counts[1.5] / 3 - counts[1.0]) <= 3000
    assert counts[1.5] / sum(counts.values()) > .70
    restored = json.loads(json.dumps(records))
    assert scheduled_task(dict(seed=7), schedule, 0, 200, records) == scheduled_task(
        dict(seed=7), schedule, 0, 200, restored
    )
    for weights in ([1], [1, 0], [1, float("nan")]):
        with pytest.raises(ValueError, match="Decision weights"):
            validate_schedule([{**schedule[0], "decision_weights": weights}])


def test_decision_counts_distinguish_inherited_and_explicit_noise():
    task = dict(seed=7, initial_velocity_noise=.02)
    schedule = [dict(until_fraction=1, decision_weights=[1, 1], scenarios=[
        dict(desired_velocity=[1.5, 0]),
        dict(desired_velocity=[1.5, 0], initial_velocity_noise=.04),
    ])]
    first = scheduled_task(task, schedule, 0, 0, [])
    second = scheduled_task(task, schedule, 0, 1, [dict(scenario_task=first, steps=100)])
    records = [dict(scenario_task=first, steps=100), dict(scenario_task=second, steps=500)]
    assert scheduled_task(task, schedule, 0, 2, records)["initial_velocity_noise"] == .02


def test_capped_curriculum_covers_both_warmup_speeds_without_increasing_budget():
    from src.paths import ROOT

    schedule = json.loads((ROOT / "tests/data/curriculum-2-2p5m.json").read_text())
    validate_schedule(schedule)
    task = dict(seed=7, max_steps=3000)
    records, steps, warmup_speeds = [], 0, []
    while steps < 15000:
        current = scheduled_task(task, schedule, steps / 15000, len(records), records,
                                 total_steps=15000)
        restored = json.loads(json.dumps(records))
        assert scheduled_task(task, schedule, steps / 15000, len(records), restored,
                              total_steps=15000) == current
        assert 0 < current["max_steps"] <= 3000
        if steps < 3000:
            assert current["max_steps"] <= 500
            warmup_speeds.append(current["desired_velocity"][0])
            assert steps + current["max_steps"] <= 3000
        records.append(dict(scenario_task=current, steps=current["max_steps"]))
        steps += current["max_steps"]
    assert steps == 15000
    assert warmup_speeds.count(2.0) == warmup_speeds.count(2.25) == 3
    assert task["max_steps"] == 3000  # Validation's saved horizon is not shortened.
    counts = {v: sum(r["steps"] for r in records
                     if r["scenario_task"]["desired_velocity"][0] == v)
              for v in (2., 2.25, 2.5)}
    assert counts == {2.: 4500, 2.25: 4500, 2.5: 6000}
    assert all(row["steps"] == 3000 for row in records[6:])
    for cap in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            validate_schedule([{**schedule[0], "until_fraction": 1., "max_episode_steps": cap}])


def test_curriculum_cap_stops_exactly_at_a_nondivisible_stage_boundary():
    schedule = [dict(until_fraction=.3, max_episode_steps=4, scenarios=[{}]),
                dict(until_fraction=1., max_episode_steps=4, scenarios=[{}])]
    task = dict(seed=7, max_steps=30)
    records = []
    lengths = []
    for step in (0, 4, 7, 11, 15, 19):
        current = scheduled_task(task, schedule, step / 21, len(records), records,
                                 total_steps=21)
        lengths.append(current["max_steps"])
        records.append(dict(scenario_task=current, steps=current["max_steps"]))
    assert lengths == [4, 3, 4, 4, 4, 2]


@pytest.mark.parametrize("version", ["speed-v1", "speed-yaw-v1"])
def test_full_model_stage_keeps_critic_optimizer_and_resumes_exactly(tmp_path, version):
    source, full, stopped, resumed = [tmp_path / name for name in (
        "source", "full", "stopped", "resumed"
    )]
    main(argv=["--algorithm", "ppo", "--reward-version", version, "--action-limit", "1",
               "--max-steps", "5", "--total-steps", "10", "--rollout-steps", "8",
               "--batch-size", "4", "--epochs", "2", "--output", str(source)])
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([dict(until_fraction=1, decision_weights=[1, 3], scenarios=[
        dict(desired_velocity=[1.0, 0]), dict(desired_velocity=[1.5, 0]),
    ])]))
    settings = ["--finetune-from", str(source / "checkpoint.pt"), "--seed", "29",
                "--total-steps", "15", "--max-steps", "5", "--save-every", "1",
                "--training-schedule", str(schedule), "--alpha", "0.0001"]
    main(argv=[*settings, "--output", str(full)])
    main(argv=[*settings, "--stop-after-episodes", "2", "--output", str(stopped)])
    main(argv=["--resume", str(stopped / "training_latest.pt"), "--output", str(resumed)])
    original = torch.load(source / "checkpoint.pt", weights_only=True)
    initial = torch.load(full / "initial_policy.pt", weights_only=True)
    for key in ("actor", "critic", "learn_steps"):
        _assert_equal(initial[key], original[key])
    assert original["optimizer"]["state"]
    _assert_equal(initial["optimizer"]["state"], original["optimizer"]["state"])
    assert initial["optimizer"]["param_groups"][0]["lr"] == 1e-4
    assert initial["config"]["alpha"] == 1e-4
    _assert_equal(torch.load(full / "checkpoint.pt", weights_only=True),
                 torch.load(resumed / "checkpoint.pt", weights_only=True))
    reports = [json.loads((path / "report.json").read_text()) for path in (full, resumed)]
    assert reports[0]["episodes"] == reports[1]["episodes"]
    assert reports[0]["real_gradient_updates"] > 0
    with pytest.raises(SystemExit):
        main(argv=[*settings, "--clip-ratio", "0.3", "--output", str(tmp_path / "invalid")])


def test_serial_combined_blocks_resume(tmp_path):
    """An unfinished rollout crosses from weighted flat to push with identical RNG state."""
    schedule = json.loads((CONFIGS / "training/robustness.json").read_text())
    schedule["blocks"] = [dict(stage="mixed", repeat=1, scenes=["flat", "push"])]
    path = tmp_path / "blocks.json"
    path.write_text(json.dumps(schedule))
    args = ["--algorithm", "ppo", "--reward-version", "speed-yaw-v1",
            "--pd-config", str(CONFIGS / "training/policy-schedule.json"),
            "--action-layout", "combined-v1", "--action-limit", "1",
            "--training-schedule", str(path), "--max-steps", "3", "--seed", "42",
            "--desired-velocity", "2", "0", "--rollout-steps", "6", "--batch-size", "3"]
    full, stop, resume = [tmp_path / name for name in ("full", "stop", "resume")]
    main(argv=args + ["--output", str(full)])
    main(argv=args + ["--output", str(stop), "--stop-after-episodes", "1"])
    main(argv=["--resume", str(stop / "training_latest.pt"), "--output", str(resume)])
    rows = _report(full)["episodes"]
    assert rows == _report(resume)["episodes"]
    assert rows[1]["scenario_task"]["seed"] == 1051
    assert len(rows[1]["pulses"]) == 3
    _assert_equal(torch.load(full / "checkpoint.pt", weights_only=True),
                  torch.load(resume / "checkpoint.pt", weights_only=True))


@pytest.mark.parametrize("algorithm", ["ddpg", "td3", "sac"])
def test_independent_training_crosses_stage_on_resume(tmp_path, algorithm):
    """A zero mean explores from reset and replay continues across the first push stage."""
    from src.simulation.graded import FAMILIES
    from src.simulation.mujoco import shared_flat_models

    schedule = json.loads((CONFIGS / "training/robustness.json").read_text())
    del schedule["transfer_repeats"]
    schedule.update(mode="independent", actor_action_cost=1., graded="terrain/graded.json",
                    levels={family: [1, 2] for family in FAMILIES},
                    blocks=[dict(stage="flat", repeat=1, scenes=["flat"]),
                            dict(stage="recovery", repeat=1, scenes=["push"])])
    path = tmp_path / "blocks.json"
    path.write_text(json.dumps(schedule))
    args = ["--algorithm", algorithm, "--reward-version", "speed-yaw-v1",
            "--pd-config", str(CONFIGS / "training/policy-schedule.json"),
            "--action-layout", "combined-v1", "--action-limit", "1",
            "--training-schedule", str(path), "--max-steps", "6", "--seed", "42",
            "--desired-velocity", "2", "0", "--warmup-steps", "2", "--batch-size", "2",
            "--critic-warmup-updates", "2", "--noise-sigma", ".02", "--sac-initial-std", ".02"]
    full, stop, resume = [tmp_path / name for name in ("full", "stop", "resume")]
    with shared_flat_models():
        main(argv=args + ["--output", str(full)])
        main(argv=args + ["--output", str(stop), "--stop-after-episodes", "1"])
        main(argv=["--resume", str(stop / "training_latest.pt"), "--output", str(resume)])
    initial = torch.load(full / "initial_policy.pt", weights_only=True)
    for key in ("mean.4.weight", "mean.4.bias", "feature_skip"):
        assert initial["actor"][key].count_nonzero() == 0
    if algorithm != "sac":
        _assert_equal(initial["actor"], initial["target_actor"])
    else:
        np.testing.assert_allclose(initial["actor"]["log_std_head.bias"].exp(), .02)
    snapshots = [torch.load(p / "training_latest.pt", weights_only=True) for p in (full, resume)]
    _assert_equal(*snapshots)
    assert snapshots[0]["config"]["actor_action_cost"] == 1.
    assert snapshots[0]["learn_steps"] == 10
    rows = _report(full)["episodes"]
    assert [r["stage"] for r in rows] == ["flat", "recovery"]
    assert len(rows[1]["pulses"]) == 3
    assert np.all(np.array(rows[0]["action_rms"]) > 0)
    assert snapshots[0]["actor"]["mean.4.weight"].count_nonzero()


def test_independent_course_slots_resolve_levels_and_preserve_order():
    """Each requested grade gets eight attempts even if its family falls back to L0."""
    from collections import Counter
    from src.learning.curriculum import block_task
    from src.simulation.graded import FAMILIES

    schedule = json.loads((CONFIGS / "training/robustness.json").read_text())
    schedule["blocks"] = [dict(stage="mixed", repeat=24, scenes=["flat", "push", "push"]
                               + ["graded"] * 4)]
    schedule["course"] = json.loads((CONFIGS / "terrain/traversal.json").read_text())
    schedule["graded"] = json.loads((CONFIGS / "terrain/graded.json").read_text())
    schedule["levels"] = {f: [1, 2] for f in FAMILIES}
    schedule["levels"]["mixed"] = [0, 0]
    schedule["levels"]["wave"] = [1, 1]
    counts = Counter()
    for i in range(168):
        if i % 7 < 3:
            continue
        task, label, events = block_task({"seed": 42}, schedule, [{}] * i)
        counts[label["family"], label["requested_level"]] += 1
        assert not events and task["seed"] == 42 + 1009 * i
        if label["family"] == "mixed":
            assert task["terrain_config"]["parts"][0]["kind"] == "rough"
        if label["family"] == "wave":
            assert task["terrain_config"]["amplitude"] == .02
    assert len(counts) == 12 and set(counts.values()) == {8}


def test_adaptation_prefix_and_recovery_progression():
    """Scheduled slots survive serialization, including an early end before the pulse."""
    from src.learning.curriculum import block_task

    schedule = json.loads((CONFIGS / "training/adaptation.json").read_text())
    schedule["flat_schedule"] = json.loads((CONFIGS / schedule["flat_schedule"]).read_text())
    task = dict(seed=42, max_steps=1250)
    records = []
    speeds = []
    forces = []
    for i in range(48):
        sample, label, pulses = block_task(task, schedule, records)
        assert sample["max_steps"] == (1750 if i < 16 else 1250)
        if pulses:
            forces.extend(abs(p.force_world_n[1]) for p in pulses)
        else:
            speeds.append(sample["desired_velocity"][0])
        records.append(dict(label, steps=1 if pulses else sample["max_steps"],
                            scenario_task=sample))
        if i == 15 or i == 31:
            records = json.loads(json.dumps(records))
    assert speeds[:9] == [2, 3, 1, 2.5, 1.5, 2.75, 1.25, 2.25, 1.75]
    assert forces == [50] * 36 + [75] * 36
