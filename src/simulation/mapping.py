"""Resolve the two naming conventions shipped with the real Digit models."""

from weakref import WeakKeyDictionary

import mujoco
import numpy as np

_MODEL_IDS = WeakKeyDictionary()


def _model_id(model, object_type, name, aliases):
    """Cache structural names by model lifetime, without retaining discarded models."""
    indices = _MODEL_IDS.get(model)
    if indices is None:
        indices = {}
        _MODEL_IDS[model] = indices
    key = (object_type, name, aliases)
    if key in indices:
        return indices[key]
    index = mujoco.mj_name2id(model, object_type, name)
    if index < 0 and aliases:
        for side in ("left", "right"):
            if name.startswith(side + "-"):
                suffix = name[len(side) + 1 :]
                part = "arm" if suffix.startswith("shoulder") or suffix == "elbow" else "leg"
                # The fully actuated XML names its foot body after the toe-roll joint.
                if suffix == "foot":
                    suffix = "toe-roll"
                index = mujoco.mj_name2id(
                    model, object_type, side + "-" + part + "." + suffix.lower()
                )
                break
    indices[key] = index
    return index


def digit_id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    """Return a Digit object's ID or -1, accepting either shipped naming convention.

    Names/topology are fixed for a loaded model; reload it for structural edits. Numeric model
    parameters such as gear ratios, limits and transforms are never cached here.
    """
    return _model_id(model, object_type, name, aliases=True)


def body_id(model: mujoco.MjModel, name: str) -> int:
    """Find a required body in either Digit XML."""
    try:
        return model.body(name).id
    except KeyError:
        index = digit_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if index < 0:
            raise
        return index


def model_torque_limits(model, names, declared_limits):
    limits = np.array(declared_limits, dtype=np.float64, copy=True)
    for i, name in enumerate(names):
        aid = digit_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid >= 0 and model.actuator_ctrllimited[aid]:
            bounds = model.actuator_ctrlrange[aid] * model.actuator_gear[aid, 0]
            limits[i] = min(limits[i], abs(bounds[0]), abs(bounds[1]))
    return limits


def digit_sole_pose(model, data, side):
    """Return the sole pose; the full XML only provides a toe-roll body."""
    name = side + "-foot"
    body = _model_id(model, mujoco.mjtObj.mjOBJ_BODY, name, aliases=False)
    if body >= 0:
        return data.xmat[body].reshape(3, 3).copy(), data.xpos[body].copy()
    body = digit_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise KeyError(f"Missing {side} foot")
    direction = -1 if side == "left" else 1
    end_rotation = np.array(
        [
            [0.0, -direction, 0.0],
            [direction * 0.5, 0.0, -direction * np.sin(np.pi / 3)],
            [np.sin(np.pi / 3), 0.0, 0.5],
        ]
    )
    end_position = np.array([0.0, direction * 0.05456, -0.0315])
    rotation = data.xmat[body].reshape(3, 3)
    return rotation @ end_rotation, data.xpos[body] + rotation @ end_position
