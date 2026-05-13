"""
ppo/rewards.py
--------------
Reward shaping, heuristic controller, and the warmup rollout collector.

Observation index map (FlappyBird-v0, use_lidar=False, 12 features)
--------------------------------------------------------------------
  0  last_pipe_top_y        4  next_next_pipe_top_y       8  player_rot
  1  last_pipe_bottom_y     5  next_next_pipe_bottom_y    9  h_dist_next
  2  next_pipe_top_y        6  player_y                  10  h_dist_next2
  3  next_pipe_bottom_y     7  player_vel                11  (unused / const)
"""

import random

import numpy as np
import torch
from torch.distributions import Categorical

import config as C

# ── Obs indices ────────────────────────────────────────────────────────────────
IDX_NEXT_TOP = 2   # next pipe gap top y
IDX_NEXT_BOT = 3   # next pipe gap bottom y
IDX_PLAYER_Y = 6   # bird y position
IDX_PLAYER_V = 7   # bird vertical velocity


# ── Heuristic controller ───────────────────────────────────────────────────────
def heuristic_action(obs: np.ndarray) -> int:
    """
    Rule-based controller: flap when the bird drifts below the gap centre.

    Used to seed the first rollout buffer — gives the network a meaningful
    gradient on update #1 instead of purely random exploration.
    """
    player_y   = obs[IDX_PLAYER_Y]
    player_v   = obs[IDX_PLAYER_V]
    gap_top    = obs[IDX_NEXT_TOP]
    gap_bot    = obs[IDX_NEXT_BOT]
    gap_centre = 0.5 * (gap_top + gap_bot)

    if player_y > gap_centre + 0.05:       # bird below gap centre → flap
        return 1
    if player_v > 0.3 and player_y > gap_centre:  # falling fast → pre-emptive flap
        return 1
    return 0                                # otherwise glide


# ── Reward shaping ─────────────────────────────────────────────────────────────
def shape_reward(base_r: float, info: dict, prev_score: int):
    """
    Augment the raw environment reward with two shaping terms.

    Shaping terms
    -------------
    +1.5  extra bonus whenever a new pipe is cleared (encourages scoring)
    -0.02 * |player_y - gap_centre|  alignment penalty (keeps bird centred)

    Returns
    -------
    (shaped_reward, current_score)
    """
    score  = info.get("score", 0)
    reward = float(base_r)          # base: +1 on pipe clear, -1 on death

    if score > prev_score:
        reward += 1.5               # extra pipe bonus

    top = info.get("next_pipe_top_y")
    bot = info.get("next_pipe_bottom_y")
    py  = info.get("player_y")
    if None not in (top, bot, py):
        reward -= 0.02 * abs(py - 0.5 * (top + bot))   # alignment penalty

    return reward, score


# ── Heuristic warmup rollout ───────────────────────────────────────────────────
def heuristic_rollout_warmup(model, obs_dim: int, n_actions: int, n_steps: int):
    """
    Collect one rollout of heuristic transitions to warm-start PPO.

    90 % heuristic + 10 % random to add variety.  Runs a single env so
    it is safe to call before SubprocVecEnv is started.

    Returns
    -------
    obs_buf, act_buf, logp_buf, adv_buf, ret_buf   (for ppo_update)
    """
    from ppo.gae import compute_gae
    from envs.wrappers import make_single_env

    print(f"[Warmup] Collecting {n_steps:,} heuristic transitions ...")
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

    # Bootstrap terminal value
    with torch.no_grad():
        s = torch.tensor(obs, dtype=torch.float32, device=C.DEVICE).unsqueeze(0)
        _, next_val = model.forward(s)
        next_val = next_val.cpu().numpy().flatten()

    adv_buf, ret_buf = compute_gae(rew_buf, val_buf, done_buf, next_val)
    env.close()
    print(f"[Warmup] Done. Mean shaped reward: {rew_buf.mean():.4f}")
    return obs_buf, act_buf, logp_buf, adv_buf, ret_buf
