"""Headless Gymnasium adapter preserving each versioned task's action units."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.learning.baselines import policy_env


class DigitResidualEnv(gym.Env):
    """Expose the Digit residual task with Gymnasium reset/termination semantics.

    Instant and filtered tasks use four joint angles in radians. Terrain-v4 uses six.
    Speed-v1 uses three normalized yaw and forward corrections. Speed-yaw-v1 uses
    two actions for yaw and speed, four for hip and knee targets (hip-knee-v1),
    or all six (combined-v1).
    Observations retain float64 physical values and mixed frames documented in interfaces.md.
    The adapter owns one simulation. Rendering stays in the existing simulation/evaluation CLI.
    """

    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, **task_options):
        options = dict(
            reference="alip",
            task_mode="velocity",
            reward_version="filtered-v2",
            max_steps=3000,
            desired_velocity=(0.05, 0.0),
            initial_velocity_noise=0.02,
        )
        options.update(task_options)
        self.core = policy_env(**options)
        self.np_random = self.core.rng
        self.action_space = spaces.Box(
            -self.core.action_limit,
            self.core.action_limit,
            shape=(self.core.action_dim,),
            dtype=np.float64,
        )
        self.observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(self.core.observation_dim,),
            dtype=np.float64,
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset physics and reference; an explicit seed restarts the initial-noise sequence."""
        if options:
            raise ValueError("Configure the task at construction; reset options are not supported")
        super().reset(seed=seed)
        self.core.rng = self.np_random
        observation = self.core.reset()
        return observation, dict(
            reference=self.core.reference,
            task_mode=self.core.task_mode,
            reward_version=self.core.reward_version,
            control_dt=self.core.control_dt,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one bounded task action and return fresh state and diagnostics."""
        observation, reward, _ = self.core.step(action)
        info = dict(self.core.last_info)
        return observation, reward, info["terminated"], info["truncated"], info
