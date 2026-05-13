"""
envs/wrappers.py
-----------------
Environment wrappers and factory functions for FlappyBird-v0.

Notes
-----
- SkipFrame repeats the same action for `skip` game frames and accumulates
  reward.  It was used during training (skip=3) on an older Kaggle version
  of flappy-bird-gymnasium.
- flappy-bird-gymnasium >= 0.4.0 has an internal step-accumulator that
  conflicts with SkipFrame when the env is stepped from the MAIN process
  (observations freeze).  The SubprocVecEnv (which runs envs in separate
  worker processes) is NOT affected.  For local inference use skip=0.
"""

import functools
import gymnasium as gym
import flappy_bird_gymnasium  # noqa — registers FlappyBird-v0

from config import FRAME_SKIP


class SkipFrame(gym.Wrapper):
    """Repeat action for `skip` frames; accumulate reward."""

    def __init__(self, env: gym.Env, skip: int):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_r = 0.0
        for _ in range(self._skip):
            obs, r, terminated, truncated, info = self.env.step(action)
            total_r += r
            if terminated or truncated:
                break
        return obs, total_r, terminated, truncated, info


def make_single_env(seed: int = 0, render_mode=None) -> gym.Env:
    """
    Create a single FlappyBird-v0 environment.

    The SkipFrame wrapper is applied only when FRAME_SKIP > 0.
    Worker subprocesses can safely use SkipFrame; the main process
    should leave FRAME_SKIP=0 for inference (avoids obs-freeze bug).
    """
    env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=render_mode)
    if FRAME_SKIP > 0:
        env = SkipFrame(env, skip=FRAME_SKIP)
    env.reset(seed=seed)
    return env


def make_env_fn(seed: int = 0):
    """
    Return a zero-argument callable that creates a single env.

    functools.partial is used so the callable is picklable (required for
    multiprocessing spawn context on Windows / macOS).
    """
    return functools.partial(make_single_env, seed=seed)
