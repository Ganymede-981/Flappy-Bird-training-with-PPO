import random

import numpy as np
import torch
from torch.distributions import Categorical

import config as C

IDX_NEXT_TOP = 2 
IDX_NEXT_BOT = 3  
IDX_PLAYER_Y = 6  
IDX_PLAYER_V = 7  


def heuristic_action(obs: np.ndarray) -> int:
    player_y   = obs[IDX_PLAYER_Y]
    player_v   = obs[IDX_PLAYER_V]
    gap_top    = obs[IDX_NEXT_TOP]
    gap_bot    = obs[IDX_NEXT_BOT]
    gap_centre = 0.5 * (gap_top + gap_bot)

    if player_y > gap_centre + 0.05:
        return 1
    if player_v > 0.3 and player_y > gap_centre:
        return 1
    return 0


def shape_reward(base_r: float, info: dict, prev_score: int):
    score  = info.get("score", 0)
    reward = float(base_r)

    if score > prev_score:
        reward += 1.5

    top = info.get("next_pipe_top_y")
    bot = info.get("next_pipe_bottom_y")
    py  = info.get("player_y")
    if None not in (top, bot, py):
        reward -= 0.02 * abs(py - 0.5 * (top + bot))

    return reward, score
def heuristic_rollout_warmup(model, obs_dim: int, n_actions: int, n_steps: int):
    from ppo.gae import compute_gae
    from envs.wrappers import make_single_env

    print(f"Collecting {n_steps:,} heuristic transitions")
    env = make_single_env(seed=C.SEED)

    obs_buf  = np.zeros((n_steps, 1, obs_dim), dtype=np.float32)
    act_buf  = np.zeros((n_steps, 1),          dtype=np.int64)
    rew_buf  = np.zeros((n_steps, 1),          dtype=np.float32)
    done_buf = np.zeros((n_steps, 1),          dtype=np.float32)
    val_buf  = np.zeros((n_steps, 1),          dtype=np.float32)
    logp_buf = np.zeros((n_steps, 1),          dtype=np.float32)

    obs, _ = env.reset(seed=C.SEED)
    prev_score = 0

    for t in range(n_steps):
        action = (
            heuristic_action(obs) if random.random() > 0.10
            else random.randrange(n_actions)
        )

        with torch.no_grad():
            s      = torch.tensor(obs, dtype=torch.float32, device=C.DEVICE).unsqueeze(0)
            logits, value = model.forward(s)
            dist   = Categorical(logits=logits)
            logp   = dist.log_prob(torch.tensor([action], device=C.DEVICE))

        next_obs, base_r, term, trunc, info = env.step(action)
        done = term or trunc
        rew, prev_score = shape_reward(base_r, info, prev_score)

        obs_buf[t, 0]  = obs
        act_buf[t, 0]  = action
        rew_buf[t, 0]  = rew
        done_buf[t, 0] = float(done)
        val_buf[t, 0]  = value.item()
        logp_buf[t, 0] = logp.item()

        obs = next_obs
        if done:
            obs, _ = env.reset()
            prev_score = 0

    with torch.no_grad():
        s = torch.tensor(obs, dtype=torch.float32, device=C.DEVICE).unsqueeze(0)
        _, next_val = model.forward(s)
        next_val = next_val.cpu().numpy().flatten()

    adv_buf, ret_buf = compute_gae(rew_buf, val_buf, done_buf, next_val)
    env.close()
    print(f"Done. Mean shaped reward: {rew_buf.mean():.4f}")
    return obs_buf, act_buf, logp_buf, adv_buf, ret_buf
