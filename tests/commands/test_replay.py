"""Replay-only passive dynamics must not extend or change scored episodes."""

from copy import deepcopy

import numpy as np
import pytest

from src.commands.replay import VideoTail, _advance_passive
from src.learning.baselines import make_baseline
from src.learning.rollout import EpisodeMetrics


def test_post_failure_video_advances_real_physics_without_rescoring():
    env = make_baseline("fourier", max_steps=10, initial_velocity_noise=0)
    env.physics.audit_contacts = True
    env.reset()
    # Trigger a real physical boundary; passive rendering must preserve its final record.
    env.physics.d.qpos[2] = .79
    action = np.zeros(4)
    _, reward, done = env.step(action)
    assert done and not env.truncated
    audit = env.contact_report()
    assert audit["preparation_ticks"] == 2000
    assert audit["powered_ticks"] == 2000 + env.physics_steps
    assert not env.resume_for_video()
    metrics = EpisodeMetrics(env.desired_velocity, env.action_limit, env.max_steps)
    metrics.add(action, reward, env.last_info)
    report = metrics.finish(env.last_info)
    info = deepcopy(env.last_info)
    qpos = env.physics.d.qpos.copy()
    before = float(env.physics.d.time)
    _advance_passive(env, before + .04)
    assert env.physics.d.time == pytest.approx(before + .04, abs=1e-10)
    assert not np.array_equal(qpos, env.physics.d.qpos)
    np.testing.assert_array_equal(env.physics.d.ctrl, 0)
    assert env.last_info == info
    assert metrics.finish(env.last_info) == report
    assert env.termination and not env.truncated


def test_video_resumes_interrupted_decision_then_stops_driving_on_fall():
    """An early corridor crossing keeps its score and cannot suppress a later fall."""
    env = make_baseline("alip", max_steps=10, initial_velocity_noise=0)
    env.physics.audit_contacts = True
    env.reset()
    env.initial_xyz[1] += .31
    action = np.zeros(env.action_dim)
    state, _, done = env.step(action)
    assert done and env.physics_steps == 1
    original = env.last_info
    decisions = []

    def actor(state):
        """Record each actual replanning instant."""
        decisions.append(env.physics.d.time)
        return action

    tail = VideoTail(env, actor, state, action, False)
    assert tail.advance(.02)["mode"] == "controlled"
    with pytest.raises(ValueError, match="scored rollout"):
        env.contact_report()
    assert env.steps == 1 and env.physics_steps == 40 and not decisions
    assert tail.advance(.04)["mode"] == "controlled"
    assert decisions == pytest.approx([.02]) and env.last_info["unscored_video"]
    env.physics.d.qpos[2] = .79
    assert tail.advance(.06)["control_stop"] == "fall"
    assert tail.advance(.08)["mode"] == "passive"
    assert env.physics.d.time == pytest.approx(.08)
    assert decisions == pytest.approx([.02, .04])
    assert original["termination_reason"] == tail.reason == "lateral_boundary"
    assert original["physics_steps"] == 1 and "unscored_video" not in original
    env.reset()
    assert env.physics.contact_audit.ticks == 0
    env.initial_xyz[1] += .31
    assert env.step(action)[2] and env.physics_steps == 1


def test_replay_resolves_heightfield_beside_lane_file(tmp_path):
    """An invalid height grid must be read before replay opens a renderer."""
    import json

    from src.commands.replay import main
    from src.paths import ROOT

    lane = tmp_path / "lane.json"
    lane.write_text(json.dumps(dict(kind="heightfield", file="lane.npy", grid=.5, start=7)))
    np.save(tmp_path / "lane.npy", np.zeros((3, 4)))
    with pytest.raises(ValueError, match="nonconstant heights"):
        main(["--checkpoint", "TD3", str(ROOT / "models/checkpoints/td3.pt"),
              "--seed", "42", "--terrain-config", str(lane), "--output", str(tmp_path / "video")])
