"""Load a walking method or Python extension for simulation at 50 Hz."""

import json
import math
from pathlib import Path
import runpy

from src.paths import CONFIGS, ROOT

CONTROLLERS = CONFIGS / "controllers"
METHODS = tuple(sorted(p.stem for p in CONTROLLERS.glob("*.json")))
PRESETS = ("published", "optimized", "demo")


def method_config(name: str, preset: str = "published") -> dict:
    """Read fresh settings for the published gait, uneven ground or the training demo."""
    if name not in METHODS or preset not in PRESETS:
        raise ValueError(f"Unknown walking method or preset: {name}, {preset}")
    spec = json.loads((CONTROLLERS / f"{name}.json").read_text())
    rough = spec.pop("uneven_ground", None)
    demo = spec.pop("demo_control", None)
    demo_actor = spec.pop("demo_checkpoint", None)
    spec.pop("adapted_checkpoint", None)
    if preset == "demo":
        if demo_actor:
            spec["checkpoint"] = demo_actor
        if demo is not None:
            spec["control"] = demo
        elif "checkpoint" in spec:
            spec["control"] = json.loads((CONFIGS / "training/policy-schedule.json").read_text())
    if preset == "optimized":
        if not rough:
            raise ValueError(f"{name} has no optimized gait")
        control = spec["control"]
        control["walking_parameters"]["step_width_"] = rough["step_width_m"]
        anchors = {a["speed_m_s"]: a for a in control["speed_schedule"]["anchors"]}
        for speed, changes in rough.get("anchors", {}).items():
            if float(speed) not in anchors:
                raise ValueError(f"{name} has no speed schedule anchor at {speed} m/s")
            anchors[float(speed)].update(changes)
    return spec


def extension(path: Path, *, planner: bool = False):
    """Load a placement function, a full gait class or a feedback controller."""
    module = runpy.run_path(str(path))
    if planner:
        if isinstance(module.get("Gait"), type):
            return module["Gait"]
        if callable(module.get("plan")):
            return module["plan"]
        raise ValueError(f"{path} must define plan(step) or class Gait")
    if "Controller" in module:
        return module["Controller"]()
    if callable(module.get("controller")):
        return module["controller"]
    raise ValueError(f"{path} must define controller(state, command) or class Controller")


def check_walker(spec: dict, *, controller=None, planner=None, rl_off: bool = False) -> None:
    """Reject incompatible combinations before loading weights or creating reports."""
    if isinstance(planner, type):
        if controller is not None or "reference" in spec or "checkpoint" in spec:
            raise ValueError("A standalone Gait supplies its own gait and feedback")
    elif planner is not None and (spec.get("reference") != "mpc" or "checkpoint" in spec):
        raise ValueError("plan(step) requires an ALIP-MPC gait. Use --method alip-mpc")
    if controller is not None and "checkpoint" in spec:
        raise ValueError("--controller requires a model-based gait")
    if rl_off and "checkpoint" not in spec:
        raise ValueError("--rl-off requires an RL method")
    if "control" in spec:
        check_control(spec["control"], standalone=isinstance(planner, type))


def check_control(control: dict, *, standalone: bool = False) -> None:
    """Validate the control fields needed before a walk or push can start."""
    required = {"kp", "kd_ratio", "feed_forward_torque"}
    if not standalone:
        required.update(("walking_parameters", "speed_schedule"))
    if not isinstance(control, dict) or not required <= control.keys():
        raise ValueError("Expected the full control object with " + ", ".join(sorted(required)))
    if standalone:
        return
    schedule = control["speed_schedule"]
    timing = ("settle_s", "standing_start_limit_m_s", "acceleration_m_s2")
    if (not isinstance(schedule, dict) or not schedule.get("anchors")
            or not all(isinstance(schedule.get(k), (int, float)) and math.isfinite(schedule[k])
                       for k in timing)
            or schedule["acceleration_m_s2"] <= 0):
        raise ValueError("Expected a complete speed_schedule with positive acceleration")


def make_walker(spec: dict, task: dict, *, controller=None, planner=None,
                rl_off: bool = False) -> tuple:
    """Build an environment and its observation-to-action callback for one episode."""
    from src.learning.baselines import baseline_policy, make_baseline, policy_env

    if isinstance(planner, (str, Path)):
        planner = extension(planner, planner=True)
    if planner is not None and not isinstance(planner, type) and not spec:
        spec = method_config("alip-mpc")
    check_walker(spec, controller=controller, planner=planner, rl_off=rl_off)
    if isinstance(planner, type):
        from src.learning.env import LocomotionEnv

        env = LocomotionEnv(**task, reference="custom", planner=planner(),
                            control_config=spec.get("control"), task_mode="velocity",
                            reward_version="filtered-v2")
        return env, baseline_policy(env)
    control = spec["control"]
    if "checkpoint" in spec:
        import numpy as np
        from src.learning.policies import load_frozen_policy

        policy = load_frozen_policy(ROOT / spec["checkpoint"])
        env = policy_env(**(policy.task | task | {"control_config": control}))
        if rl_off:
            return env, lambda state: np.zeros(env.action_dim)
        return env, lambda state: policy.agent.choose_action(state, 0, True)
    if isinstance(controller, (str, Path)):
        controller = extension(controller)
    elif isinstance(controller, type):
        controller = controller()
    if controller is not None and not callable(controller):
        raise TypeError("Expected controller(state, command) or a Python file")
    reference = spec["reference"]
    key = "tracking_config" if reference.endswith("-straight") else "feedback_config"
    settings = {key: spec["feedback"]}
    if planner is not None:
        settings["foot_planner"] = planner
    env = make_baseline(reference, control_config=control, **task, **settings)
    return env, baseline_policy(env, controller)
