"""Prepare a standing state through real dynamics before the Fourier gait."""

import mujoco
import numpy as np
from src.reference.alip import AlipReference
from src import robot as utils


def prepare_fourier(physics, envelope, limit_torque=True):
    reference = AlipReference(1)
    reference.initialize()
    reference.controller.enable_effective_torque_limits = limit_torque
    names = [
        name
        for name in utils.MOTOR_NAMES
        if utils.digit_id(physics.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) >= 0
    ]
    indices = [utils.MOTOR_NAMES.index(name) for name in names]
    steps = round(1.0 / physics.m.opt.timestep)
    start = float(physics.d.time)
    max_tilt = 0.0
    for _ in range(steps):
        command, _, _, velocity, _, _, _ = reference.update(physics)
        motors = np.array(command.motors, copy=True)
        effort = motors["torque"] + motors["damping"] * (motors["velocity"] - velocity)
        physics.step(envelope.apply(effort[indices], names, physics.motor_speed()), names)
        tilt = float(np.arccos(np.clip(1 - 2 * np.sum(physics.d.qpos[4:6] ** 2), -1.0, 1.0)))
        max_tilt = max(max_tilt, tilt)
        if tilt > 0.8 or physics.d.qpos[2] < 0.5:
            raise RuntimeError("Fourier standing preparation failed")
    result = dict(
        steps=steps,
        duration=float(physics.d.time - start),
        max_tilt=max_tilt,
        final_base_z=float(physics.d.qpos[2]),
        max_joint_speed=float(max(abs(physics.d.qvel))),
    )
    # Begin a new gait clock while preserving the integrated pose and velocity.
    physics.d.time = 0.0
    mujoco.mj_forward(physics.m, physics.d)
    return result
