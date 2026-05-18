import functools
import gymnasium as gym
import flappy_bird_gymnasium

from config import FRAME_SKIP


class SkipFrame(gym.Wrapper):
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
    env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=render_mode)
    if FRAME_SKIP > 0:
        env = SkipFrame(env, skip=FRAME_SKIP)
    env.reset(seed=seed)
    return env


def make_env_fn(seed: int = 0):
    return functools.partial(make_single_env, seed=seed)
