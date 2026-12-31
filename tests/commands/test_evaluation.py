"""Matched-task comparisons, failure-aware metrics and real frozen-policy orchestration."""

from copy import deepcopy
import json

import pytest
import torch

from src.commands.benchmark import main
from src.learning.evaluation import (
    comparison_task,
    require_test_seeds,
    selection_key,
    summarize_episodes,
)
from src.paths import CHECKPOINTS, ROOT


def episode(reason="time_limit", speed=0.05, cycles=True):
    return dict(
        termination_reason=reason,
        duration_seconds=60 if reason == "time_limit" else 10,
        mean_forward_speed=speed,
        velocity_rmse=[0.04, 0.01],
        filtered_velocity_rmse=[0.007, 0.002],
        cycle_velocity_rmse=[0.006, 0.003] if cycles else None,
        max_lateral_offset=0.1 if reason == "time_limit" else 0.3,
        max_tilt=0.04,
        action_bound_fraction=0.02,
        torque_saturation_fraction=0.01,
        score=48 if reason == "time_limit" else -1,
        steps=3000 if reason == "time_limit" else 500,
        physics_steps=120000 if reason == "time_limit" else 20000,
    )


def test_aggregate_keeps_failed_episodes_and_missing_cycle_measurements():
    result = summarize_episodes([episode(), episode("lateral_boundary", 0.09, cycles=False)])
    assert result["episodes"] == 2
    assert result["full_duration_rate"] == 0.5
    assert result["termination_reasons"] == {"time_limit": 1, "lateral_boundary": 1}
    assert result["mean_duration_seconds"] == 35
    assert result["mean_forward_speed"] == pytest.approx(0.07)
    assert result["forward_speed_episode_std"] == pytest.approx(0.0282842712474619)
    assert result["max_lateral_offset"] == 0.3
    assert result["episodes_with_cycle_metrics"] == 1
    assert result["mean_cycle_velocity_rmse"] == [0.006, 0.003]
    assert result["total_control_steps"] == 3500
    assert result["total_physics_steps"] == 140000


def test_terrain_traversal_followed_by_failure_is_not_success():
    rows = [dict(episode(), terrain_end_crossed=True, terrain_contact_steps=12),
            dict(episode("fall"), terrain_end_crossed=True, terrain_contact_steps=8),
            dict(episode(), terrain_end_crossed=False, terrain_contact_steps=0)]
    summary = summarize_episodes(rows)
    assert summary["terrain_traversed_count"] == 2
    assert summary["terrain_traversed_and_completed_count"] == 1
    assert summary["terrain_contact_steps"] == 20


def test_selection_prioritizes_completion_before_tracking_and_preserves_ties():
    good = summarize_episodes([episode()])
    failed = summarize_episodes([episode("fall")])
    failed["mean_cycle_velocity_rmse"] = [0.0, 0.0]
    assert selection_key(good) > selection_key(failed)
    worse_tracking = dict(good, mean_cycle_velocity_rmse=[0.02, 0])
    worse_drift = dict(good, max_lateral_offset=0.2)
    saturated = dict(good, mean_action_bound_fraction=0.9)
    unmeasured = dict(good, mean_cycle_velocity_rmse=None)
    assert all(
        selection_key(good) > selection_key(row)
        for row in [worse_tracking, worse_drift, saturated, unmeasured]
    )
    assert selection_key(good) == selection_key(deepcopy(good))


def test_incomplete_candidates_use_duration_before_tracking_with_versioned_replay():
    short = dict(
        summarize_episodes([episode("lateral_boundary")]),
        mean_duration_seconds=22.3,
        mean_cycle_velocity_rmse=[0.0109, 0.003],
    )
    long = dict(short, mean_duration_seconds=50.5, mean_cycle_velocity_rmse=[0.0159, 0.003])
    assert selection_key(long) > selection_key(short)
    assert selection_key(long, "completion-tracking-v1") < selection_key(
        short, "completion-tracking-v1"
    )
    # Completion remains first, including partially completed validation batches.
    partial = dict(short, full_duration_rate=0.5, mean_duration_seconds=31.0)
    assert selection_key(partial) > selection_key(long)
    assert selection_key(dict(partial, mean_duration_seconds=45.0)) > selection_key(partial)
    assert selection_key(short) > selection_key(dict(short, mean_cycle_velocity_rmse=None))
    # Floating time accumulation cannot outrank tracking once every episode completes.
    complete = dict(short, full_duration_rate=1.0, mean_duration_seconds=60.0)
    slower = dict(long, full_duration_rate=1.0, mean_duration_seconds=60.0000000001)
    assert selection_key(complete) > selection_key(slower)
    assert max([short, dict(short)], key=selection_key) is short
    with pytest.raises(ValueError, match="Unknown selection rule"):
        selection_key(short, "unknown-v3")


def test_comparison_checks_controllers_and_does_not_mutate_checkpoint_settings():
    saved = torch.load(CHECKPOINTS / "auxiliary/ppo-slow.pt", map_location="cpu", weights_only=True)
    other = deepcopy(saved)
    other["config"]["task"]["seed"] = 99
    other["config"]["task"]["max_steps"] = 2000
    task = comparison_task([saved, other], max_steps=1500)
    assert task["max_steps"] == 1500
    assert "seed" not in task
    assert saved["config"]["task"]["max_steps"] == 3000
    assert other["config"]["task"]["max_steps"] == 2000
    with pytest.raises(ValueError, match="different task/controller"):
        comparison_task([saved, other])
    other["config"]["task"]["control_config"]["kd_ratio"] = 0.7
    with pytest.raises(ValueError, match="different task/controller"):
        comparison_task([saved, other], max_steps=1500)
    del other["config"]["task"]["control_config"]
    with pytest.raises(ValueError, match="lacks saved"):
        comparison_task([other])


def test_benchmark_replays_real_weights_with_matched_reference_and_frozen_reports(tmp_path):
    output = tmp_path / "comparison"
    assert (
        main(
            [
                "--checkpoint",
                "ppo",
                str(CHECKPOINTS / "auxiliary/ppo-slow.pt"),
                "--episodes",
                "1",
                "--seeds",
                "17",
                "--max-steps",
                "3",
                "--workers",
                "2",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert "| ppo | 1/1 |" in (output / "summary.md").read_text()
    assert set(summary["policies"]) == {"reference", "ppo"}
    assert summary["task"]["max_steps"] == 3
    for name in ("reference", "ppo"):
        aggregate = summary["policies"][name]["aggregate"]
        assert aggregate["full_duration_count"] == 1
        assert aggregate["total_control_steps"] == 3
        assert aggregate["total_physics_steps"] == 120
        report = json.loads((output / f"{name}-seed17/report.json").read_text())
        assert report["real_gradient_updates"] == 0
        assert report["actor_parameters_changed"] is False
    provenance = json.loads((output / "provenance.json").read_text())
    weights = [item for item in provenance["inputs"]
               if item["path"] == "models/checkpoints/auxiliary/ppo-slow.pt"]
    assert len(weights) == 1 and weights[0]["bytes"] > 0


def test_benchmark_excludes_known_training_and_selection_seeds():
    saved = dict(config={"task": {"seed": 7}}, selection={"validation_seeds": [101, 103]})
    require_test_seeds([saved], [211, 223])
    for seeds in ([7], [101, 211]):
        with pytest.raises(ValueError, match="overlap training or checkpoint validation"):
            require_test_seeds([saved], seeds)
    latest = dict(
        config={"task": {"seed": 19}},
        training_state={
            "context": {
                "settings": {
                    "validation_every": 6000,
                    "validation_seeds": [101, 103],
                }
            }
        },
    )
    with pytest.raises(ValueError, match="overlap training or checkpoint validation"):
        require_test_seeds([latest], [103])


@pytest.mark.parametrize(
    "options",
    [
        ["--seeds", "17", "17"],
        ["--workers", "0"],
        ["--max-steps", "0"],
    ],
)
def test_benchmark_invalid_comparison_creates_no_run(tmp_path, options):
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--checkpoint",
                "ppo",
                str(CHECKPOINTS / "auxiliary/ppo-slow.pt"),
                "--output",
                str(output),
                *options,
            ]
        )
    assert error.value.code == 2
    assert not output.exists()


def test_benchmark_records_worker_failure_without_claiming_a_complete_comparison(tmp_path):
    saved = torch.load(CHECKPOINTS / "auxiliary/ppo-slow.pt", map_location="cpu", weights_only=True)
    del saved["actor"]
    broken = tmp_path / "broken.pt"
    torch.save(saved, broken)
    output = tmp_path / "failed-run"
    assert (
        main(
            [
                "--checkpoint",
                "broken",
                str(broken),
                "--seeds",
                "17",
                "--episodes",
                "1",
                "--max-steps",
                "1",
                "--workers",
                "2",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert len(summary["failures"]) == 2
    assert summary["policies"] == {}
    assert "Incomplete evaluation jobs" in (output / "summary.md").read_text()


def test_run_presets_and_signed_lane(tmp_path):
    """Expand all presets and exercise both scheduled paths on the same lane."""
    import numpy as np

    from src.cli import main as dispatch
    from src.walking import METHODS, method_config
    from src.provenance import file_identity

    official = ("alip-fb", "fourier-lip", "alip-pdpi", "alip-mpc", "ppo", "ddpg", "td3", "sac")
    assert set(official) <= set(METHODS)
    lane = tmp_path / "lane.json"
    data = tmp_path / "lane.npy"
    lane.write_text(json.dumps(dict(kind="heightfield", file=data.name, grid=.5, start=7)))
    np.save(data, [[0., .03, -.02, 0], [0., -.01, .01, 0], [0., .02, -.03, 0]])
    for method in official:
        output = tmp_path / method
        options = ["--method", method, "--speed", "1", "--seed", "42",
                   "--output", str(output), "--terrain-config", str(lane)]
        spec = method_config(method)
        assert "speed_schedule" in spec["control"]
        if "checkpoint" in spec:
            assert (ROOT / spec["checkpoint"]).is_file()
        else:
            assert spec["reference"] and spec["feedback"]
        if method in ("alip-mpc", "ppo"):
            assert dispatch(["run", *options, "--seconds", "0.02"]) == 0
            saved = json.loads((output / "effective_config.json").read_text())
            assert saved["heightfield"] == dict(shape=[3, 4], grid_m=.5, origin_xy_m=[7, -.5],
                                                length_m=1.5, width_m=1.)
            inputs = json.loads((output / "provenance.json").read_text())["inputs"]
            native = sorted((ROOT / "src/native").glob("*.so"))
            assert native and all(file_identity(path) in inputs for path in (lane, data, *native))
    with pytest.raises(SystemExit):
        dispatch(["baseline", "--reference", "alip", "--terrain-config", str(lane),
                  "--seed", "42", "--output", str(tmp_path / "reject")])


def test_benchmark_keeps_heightfield_relative_to_scenario(tmp_path):
    """Both workers must load the original grid after the scenario is exported."""
    import numpy as np

    from src.provenance import file_identity

    scene = tmp_path / "test.json"
    data = tmp_path / "lane.npy"
    np.save(data, [[0., .03, 0.], [0., -.01, 0.]])
    scene.write_text(json.dumps(dict(terrain_config=dict(
        kind="heightfield", file=data.name, grid=.5, start=7))))
    output = tmp_path / "comparison"
    assert main(["--checkpoint", "td3", str(CHECKPOINTS / "td3.pt"),
                 "--scenario", str(scene), "--seeds", "91737", "--max-steps", "3",
                 "--episodes", "1", "--output", str(output)]) == 0
    for label in ("td3", "reference"):
        inputs = json.loads((output / f"{label}-seed91737/provenance.json").read_text())["inputs"]
        assert file_identity(data) in inputs


@pytest.mark.parametrize("method", ["alip-fb", "fourier-lip", "alip-pdpi", "alip-mpc", "custom"])
def test_walking_extensions_use_the_episode_report(tmp_path, method):
    """Load an example from its file, run one second and record the source path."""
    from src.cli import main as dispatch
    from src.provenance import file_identity

    examples = ROOT / "scripts/examples"
    if method == "custom":
        path = examples / "gait.py"
        options = ["--planner", str(path)]
    else:
        path = examples / "feedback.py"
        options = ["--method", method, "--controller", str(path)]
    output = tmp_path / "walk"
    assert dispatch(["run", *options, "--speed", "1", "--seed", "42", "--seconds", "1",
                     "--output", str(output)]) == 0
    inputs = json.loads((output / "provenance.json").read_text())["inputs"]
    assert file_identity(path) in inputs
    report = json.loads((output / "report.json").read_text())
    assert report["episodes"][0]["termination_reason"] == "time_limit"
    assert report["episodes"][0]["physics_steps"] == 2000
    assert report["real_gradient_updates"] == 0


def test_planner_example_matches_alip_mpc(tmp_path):
    """The example and native planner must give identical episode measurements."""
    from src.cli import main as dispatch

    output = tmp_path / "walk"
    assert dispatch(["run", "--method", "alip-mpc", "--planner",
                     str(ROOT / "scripts/examples/gait.py"), "--compare", "alip-mpc",
                     "--seconds", "1", "--output", str(output)]) == 0
    report = json.loads((output / "report.json").read_text())
    example, native = report["episodes"]
    assert example == native
    settings = json.loads((output / "effective_config.json").read_text())
    assert settings["alip-mpc + gait"]["foot_planner"] == "python"
    assert settings["alip-mpc + gait"]["mpc_horizon_steps"] is None
    assert settings["alip-mpc"]["mpc_horizon_steps"] == 3


def test_planner_replaces_foot_placement():
    """Use a different landing without invoking the built-in solve."""
    from src.walking import make_walker, method_config

    calls = []

    def plan(step):
        calls.append(step)
        return .12, step.stance * .19

    task = dict(desired_velocity=[1., 0.])
    env, policy = make_walker(method_config("alip-mpc"), task, planner=plan)
    state = env.reset()
    env.step(policy(state))
    controller = env.gait.controller
    assert len(calls) == controller.mpc_updates > 0
    assert controller.planned_width_m == pytest.approx(.19)


@pytest.mark.parametrize("xy", [(0.,), (0., float("nan"))])
def test_planner_rejects_bad_landing(xy):
    """Invalid foot positions must not enter the swing trajectory."""
    from src.walking import make_walker, method_config

    task = dict(desired_velocity=[1., 0.])
    env, policy = make_walker(method_config("alip-mpc"), task, planner=lambda step: xy)
    with pytest.raises(ValueError, match="two finite coordinates"):
        state = env.reset()
        env.step(policy(state))


def test_planner_rejects_incompatible_push_before_output(tmp_path):
    """Reject a placement function on a gait without a landing hook."""
    from src.cli import main as dispatch

    output = tmp_path / "push"
    with pytest.raises(SystemExit) as exc:
        dispatch(["push", "--method", "alip-fb", "--planner",
                  str(ROOT / "scripts/examples/gait.py"), "--output", str(output)])
    assert exc.value.code == 2
    assert not output.exists()


def test_planner_rejects_bad_targets_before_tracking(tmp_path):
    """A planner must return all twelve leg targets, with finite values."""
    from src.cli import main as dispatch

    source = tmp_path / "invalid.py"
    source.write_text(
        "from src.reference.planner import GaitTarget\n"
        "def plan(step): return step.mpc()\n"
        "class Gait:\n"
        "    def reset(self, state): pass\n"
        "    def update(self, state, command):\n"
        "        return GaitTarget(state.position[:6], state.velocity, 1, 0.3)\n"
    )
    with pytest.raises(ValueError, match="12 finite positions"):
        dispatch(["run", "--planner", str(source), "--speed", "1", "--seed", "42",
                  "--output", str(tmp_path / "walk")])
    report = json.loads((tmp_path / "walk/report.json").read_text())
    assert report["status"] == "failed"


def test_planner_observes_heading_stop(monkeypatch):
    """An external planner has the same heading stop as the walking baselines."""
    import numpy as np

    from src.learning.env import LocomotionEnv
    from src.reference.planner import GaitTarget

    class Gait:
        def reset(self, state):
            pass

        def update(self, state, command):
            return GaitTarget(state.position, state.velocity, 0, .3)

    env = LocomotionEnv(reference="custom", task_mode="velocity",
                        reward_version="filtered-v2", planner=Gait())
    env.reset()
    monkeypatch.setattr(env, "_heading_error", lambda: 0.51)
    _, _, done = env.step(np.zeros(env.action_dim))
    assert done and env.last_info["termination_reason"] == "heading_boundary"


@pytest.mark.parametrize("method", ["pdpi", "mpc"])
def test_feedback_maps_physical_units_to_both_stances(method):
    """Match the built-in heading and speed law with the same proportional gains."""
    import numpy as np

    from src.control import Correction
    from src.learning.baselines import baseline_policy, make_baseline

    gains = dict(heading_kp=0.3, heading_kd_s=0., speed_kp=0.4,
                 speed_ki_per_s=0., speed_feedforward_m_s=0.)
    env = make_baseline(method, feedback_config=gains, desired_velocity=(1., 0.))
    env.reset()
    env.physics.d.qpos[3:7] = [np.cos(.03), 0., 0., np.sin(.03)]
    env.filtered_velocity[0] = 0.8
    builtin = baseline_policy(env)
    custom = baseline_policy(env, lambda s, c: Correction(0.4 * (c.vx - s.vx), 0.3 * s.yaw))
    for env.stance in (-1, 1):
        observation = env._state()
        action = custom(observation)
        np.testing.assert_allclose(action, builtin(observation))
        np.testing.assert_allclose(action, [.45 * env.stance, -.45 * env.stance, .1])


def test_in_place_planner_preserves_measurements():
    """Editing a target in place must not erase the PD error."""
    from types import SimpleNamespace

    import numpy as np

    from src.control import Command
    from src.reference.planner import GaitTarget, PythonGait

    class Gait:
        def update(self, state, command):
            state.position[0] += .1
            state.velocity[1] = .2
            return GaitTarget(state.position, state.velocity, 0, .4)

    state = SimpleNamespace(position=np.zeros(12), velocity=np.zeros(12))
    q, dq, target, rate, _ = PythonGait(Gait()).targets(state, Command(1.))
    assert q[0] == dq[1] == 0.
    assert target[0] == .1 and rate[1] == .2


def test_stateful_controller_comparison(tmp_path):
    """A fresh controller sees the reset pose and reports physical corrections."""
    from src.cli import main as dispatch

    source = tmp_path / "feedback.py"
    source.write_text(
        "from src.control import Correction\n"
        "class Controller:\n"
        "    def reset(self, state): self.initial = state.base_position\n"
        "    def __call__(self, state, command):\n"
        "        assert self.initial.shape == state.foot_position('left').shape == (3,)\n"
        "        assert len(state.roll_pitch) == 2\n"
        "        return Correction(.01, -.002)\n"
    )
    output = tmp_path / "walk"
    assert dispatch(["run", "--controller", str(source), "--compare", "alip-fb",
                     "--seconds", ".04", "--output", str(output)]) == 0
    custom, default = json.loads((output / "report.json").read_text())["episodes"]
    assert custom["peak_abs_requested_forward_m_s"] == .01
    assert custom["peak_abs_requested_yaw_rad"] == .002
    assert "peak_abs_requested_yaw_rad" not in default
    settings = json.loads((output / "effective_config.json").read_text())
    assert settings["alip-fb + feedback"]["feedback_source"] == "python"
    assert "heading_kp" not in settings["alip-fb + feedback"]["tracking"]
    assert settings["alip-fb"]["feedback_source"] == "built-in"


def test_walker_uses_python_feedback_and_planner_together():
    """The two callbacks must work together without an intervening file."""
    from src.control import Correction
    from src.walking import make_walker, method_config

    calls = []

    def plan(step):
        calls.append(step.stance)
        return step.mpc()

    def controller(state, command):
        return Correction(.01, -.002)

    env, act = make_walker(method_config("alip-mpc"), dict(desired_velocity=[1., 0.]),
                           controller=controller, planner=plan)
    env.step(act(env.reset()))
    assert calls and env.last_info["requested_forward_m_s"] == .01
    settings = env.effective_configuration()
    assert settings["feedback_source"] == settings["foot_planner"] == "python"
    assert "hand_feedback" not in settings


def test_walker_rejects_unused_options():
    """Python must reject the same incompatible combinations as the CLI."""
    from src.walking import make_walker, method_config

    with pytest.raises(ValueError, match="model-based"):
        make_walker(method_config("ppo"), {}, controller=lambda state, command: None)
    with pytest.raises(ValueError, match="RL method"):
        make_walker(method_config("alip-fb"), {}, rl_off=True)
    with pytest.raises(ValueError, match="ALIP-MPC"):
        make_walker(method_config("td3"), {}, planner=lambda step: step.mpc())


def test_walker_control_override_has_a_distinct_label(tmp_path):
    """The same method with and without a control override can be paired."""
    from src.cli import main as dispatch
    from src.walking import method_config

    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(method_config("alip-mpc")["control"]))
    output = tmp_path / "pair"
    assert dispatch(["run", "--method", "alip-mpc", "--control-config", str(path),
                     "--compare", "alip-mpc", "--seconds", ".02", "--output", str(output)]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["methods"] == ["alip-mpc [candidate]", "alip-mpc"]
    assert report["episodes"][0] == report["episodes"][1]


@pytest.mark.parametrize("command", ["run", "push"])
def test_walker_rejects_partial_control_override(tmp_path, command, capsys):
    """A PD-only file cannot replace a complete scheduled control configuration."""
    from src.cli import main as dispatch

    output = tmp_path / "invalid"
    with pytest.raises(SystemExit):
        dispatch([command, "--control-config", str(ROOT / "configs/walking_pd.json"),
                  "--output", str(output)])
    assert "speed_schedule" in capsys.readouterr().err
    assert not output.exists()

    control = json.loads((ROOT / "configs/controllers/alip-mpc.json").read_text())["control"]
    control["speed_schedule"] = {}
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(control))
    with pytest.raises(SystemExit):
        dispatch([command, "--control-config", str(path), "--output", str(output)])
    assert "speed_schedule" in capsys.readouterr().err
    assert not output.exists()


def test_surface_benchmark_pairs_the_same_task(tmp_path, monkeypatch):
    """Wire both planners to the field scorer without running the terrain study."""
    from src.cli import main as dispatch
    from src.commands import run, traversal
    from src.walking import make_walker

    tasks = []

    def one_decision(spec, task, **kwargs):
        tasks.append(deepcopy(task))
        return make_walker(spec, dict(task, max_steps=1), **kwargs)

    monkeypatch.setattr(run, "make_walker", one_decision)
    output = tmp_path / "pair"
    assert dispatch(["benchmark", "--surface", "rough-a", "--planner",
                     str(ROOT / "scripts/examples/gait.py"), "--compare", "alip-mpc",
                     "--output", str(output)]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["surface"] == "rough-a"
    assert report["task"] == traversal.surface_task("rough-a")
    assert tasks == [report["task"], report["task"]]
    assert tasks[0]["max_steps"] == 1750 and tasks[0]["desired_velocity"] == [1., 0.]
    example, native = report["episodes"]
    assert example == native
    assert not example["course"]["traversal"]
    assert "no_exit_hold" in example["course"]["failures"]
    assert example["course"]["contact_audit"]["powered_ticks"] == example["physics_steps"]


def test_named_flat_scenario_keeps_low_speed_task(tmp_path):
    """A flat speed request must not force a terrain observation on a flat policy."""
    args = ["--checkpoint", "td3", str(CHECKPOINTS / "auxiliary/td3-slow.pt"),
            "--seeds", "91737", "--episodes", "1", "--max-steps", "2"]
    output = tmp_path / "flat"
    assert main([*args, "--scenario", "flat-0.2mps", "--output", str(output)]) == 0
    plan = json.loads((output / "plan.json").read_text())
    assert plan["scenario_name"] == "flat-0.2mps"
    assert plan["task"]["desired_velocity"] == [.2, 0.]
    with pytest.raises(SystemExit):
        main([*args, "--scenario", "rough-2cm", "--output", str(tmp_path / "rough")])
    assert not (tmp_path / "rough").exists()
