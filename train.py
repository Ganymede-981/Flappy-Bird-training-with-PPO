"""
train.py
--------
Main training entry point for Flappy Bird PPO.

Run
---
    python train.py                          # train from scratch (auto run-name)
    python train.py --run-name exp1          # saves to checkpoints/exp1_best.pth
    python train.py --n-envs 4              # fewer parallel envs (lower RAM)
    python train.py --total-steps 2000000
    python train.py --resume checkpoints/ppo_ckpt_1000000.pth

NOTE: New runs never overwrite checkpoints/flappy_ppo_best.pth (the pretrained
model).  Each run saves its own best to checkpoints/{run_name}_best.pth.

The if __name__ == '__main__' guard is MANDATORY for Windows/macOS
multiprocessing (spawn context).  Never remove it.
"""

import argparse
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import config as C


def parse_args():
    p = argparse.ArgumentParser(description="Train Flappy Bird PPO agent")
    p.add_argument("--n-envs",      type=int,   default=C.N_ENVS,
                   help="Number of parallel environments")
    p.add_argument("--total-steps", type=int,   default=C.TOTAL_STEPS,
                   help="Total environment steps to train for")
    p.add_argument("--resume",      type=str,   default=None,
                   help="Path to a full checkpoint (.pth) to resume from")
    p.add_argument("--run-name",    type=str,   default=None,
                   help="Name prefix for saved files (default: run_YYYYMMDD_HHMMSS). "
                        "Best model -> checkpoints/{run_name}_best.pth")
    p.add_argument("--seed",        type=int,   default=C.SEED)
    p.add_argument("--no-warmup",   action="store_true",
                   help="Skip heuristic warmup rollout")
    return p.parse_args()


# ── LR / entropy schedules ─────────────────────────────────────────────────────
def linear_lr(step: int, total: int) -> float:
    """Linear decay from LR_START to LR_END."""
    frac = 1.0 - (step / total)
    return C.LR_END + frac * (C.LR_START - C.LR_END)


def linear_ent(step: int, total: int) -> float:
    """Linear decay from ENT_COEF to ENT_COEF_END."""
    frac = 1.0 - (step / total)
    return C.ENT_COEF_END + frac * (C.ENT_COEF - C.ENT_COEF_END)


# ── Inline greedy evaluator (no frame-skip — avoids obs-freeze bug) ────────────
@torch.no_grad()
def evaluate(model, n_ep: int = 5, seed: int = 9999) -> tuple:
    """
    Run n_ep deterministic episodes without SkipFrame.
    Returns (mean_score, max_score).
    """
    import gymnasium as gym
    import flappy_bird_gymnasium  # noqa

    scores = []
    for ep in range(n_ep):
        env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=None)
        obs, _ = env.reset(seed=seed + ep)
        done = False; score = 0; steps = 0
        while not done and steps < 200_000:
            s = torch.tensor(obs, dtype=torch.float32, device=C.DEVICE).unsqueeze(0)
            action, _, _, _ = model.get_action(s, deterministic=True)
            obs, _, term, trunc, info = env.step(int(action.item()))
            done = term or trunc
            score = info.get("score", score)
            steps += 1
        scores.append(score)
        env.close()
    return float(np.mean(scores)), int(np.max(scores))


# ── Main training loop ─────────────────────────────────────────────────────────
def train(args):
    # ── Reproducibility ────────────────────────────────────────────────────────
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Run-specific output paths (never touches flappy_ppo_best.pth) ──────────
    run_name = args.run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    best_model_path = f"{C.CHECKPOINT_DIR}/{run_name}_best.pth"
    final_model_path = f"{C.CHECKPOINT_DIR}/{run_name}_final.pth"
    curves_path = f"{C.CHECKPOINT_DIR}/{run_name}_curves.png"

    # ── Lazy imports (must be inside __main__ guard for spawn) ─────────────────
    from models    import ActorCritic
    from envs      import make_env_fn, SubprocVecEnv
    from ppo       import compute_gae, ppo_update, shape_reward, heuristic_rollout_warmup
    from utils     import plot_training_curves

    os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)

    # ── Probe env dims ─────────────────────────────────────────────────────────
    import gymnasium as gym
    import flappy_bird_gymnasium  # noqa
    _env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=None)
    OBS_DIM   = _env.observation_space.shape[0]
    N_ACTIONS = _env.action_space.n
    _env.close()

    # ── Model + optimiser ──────────────────────────────────────────────────────
    model     = ActorCritic(OBS_DIM, N_ACTIONS).to(C.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR_START, eps=1e-5)

    global_step = 0
    best_mean   = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=C.DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        global_step = ckpt.get("step", 0)
        best_mean   = ckpt.get("best_mean", -1.0)
        print(f"[resume] Loaded checkpoint: step={global_step:,}  best_mean={best_mean:.1f}")

    print(f"\n{'='*60}")
    print(f"  Flappy Bird PPO  |  Device: {C.DEVICE}")
    print(f"  Run name : {run_name}")
    print(f"  Best model -> {best_model_path}")
    print(f"  N_ENVS={args.n_envs}  N_STEPS={C.N_STEPS}  BATCH={C.N_STEPS * args.n_envs:,}")
    print(f"  PPO_EPOCHS={C.PPO_EPOCHS}  MINI_BATCH={C.MINI_BATCH_SIZE}")
    print(f"  Total steps: {args.total_steps:,}")
    print(f"  OBS_DIM={OBS_DIM}  N_ACTIONS={N_ACTIONS}")
    print(f"{'='*60}\n")

    # ── Phase 1: Heuristic warmup ──────────────────────────────────────────────
    if not args.no_warmup and global_step == 0:
        obs_b, act_b, logp_b, adv_b, ret_b = heuristic_rollout_warmup(
            model, OBS_DIM, N_ACTIONS, C.N_STEPS
        )
        lr_now  = linear_lr(0, args.total_steps)
        ent_now = linear_ent(0, args.total_steps)
        ppo_update(model, optimizer, obs_b, act_b, logp_b, adv_b, ret_b, lr_now, ent_now)
        print("[Warmup] Initial PPO update complete.\n")

    # ── Phase 2: Parallel RL training ──────────────────────────────────────────
    env_fns = [make_env_fn(seed=args.seed + i) for i in range(args.n_envs)]
    vec_env = SubprocVecEnv(env_fns)
    obs     = vec_env.reset()   # [N_ENVS, OBS_DIM]

    # Rollout buffers
    obs_buf  = np.zeros((C.N_STEPS, args.n_envs, OBS_DIM), dtype=np.float32)
    act_buf  = np.zeros((C.N_STEPS, args.n_envs),           dtype=np.int64)
    rew_buf  = np.zeros((C.N_STEPS, args.n_envs),           dtype=np.float32)
    done_buf = np.zeros((C.N_STEPS, args.n_envs),           dtype=np.float32)
    val_buf  = np.zeros((C.N_STEPS, args.n_envs),           dtype=np.float32)
    logp_buf = np.zeros((C.N_STEPS, args.n_envs),           dtype=np.float32)

    prev_scores  = [0] * args.n_envs
    ep_score_buf = [0] * args.n_envs

    # Logging lists
    all_ep_scores = []
    p_loss_log, v_loss_log, ent_log, kl_log = [], [], [], []
    eval_steps_log, eval_mean_log, eval_max_log = [], [], []

    update_num = 0
    t0 = time.time()

    while global_step < args.total_steps:

        # ── Collect rollout ────────────────────────────────────────────────────
        for t in range(C.N_STEPS):
            obs_buf[t] = obs

            with torch.no_grad():
                s = torch.tensor(obs, dtype=torch.float32, device=C.DEVICE)
                actions, logps, _, values = model.get_action(s)

            actions_np = actions.cpu().numpy()
            next_obs, rews, dones, infos = vec_env.step(actions_np)

            shaped = np.zeros(args.n_envs, dtype=np.float32)
            for i in range(args.n_envs):
                r, sc = shape_reward(rews[i], infos[i], prev_scores[i])
                shaped[i]       = r
                prev_scores[i]  = sc
                ep_score_buf[i] = sc
                if dones[i]:
                    all_ep_scores.append(ep_score_buf[i])
                    ep_score_buf[i] = 0
                    prev_scores[i]  = 0

            act_buf[t]  = actions_np
            rew_buf[t]  = shaped
            done_buf[t] = dones.astype(np.float32)
            val_buf[t]  = values.cpu().numpy()
            logp_buf[t] = logps.cpu().numpy()

            obs = next_obs
            global_step += args.n_envs

        # ── Bootstrap ─────────────────────────────────────────────────────────
        with torch.no_grad():
            s = torch.tensor(obs, dtype=torch.float32, device=C.DEVICE)
            _, next_val = model.forward(s)
            next_val = next_val.cpu().numpy()

        # ── GAE ───────────────────────────────────────────────────────────────
        adv_buf, ret_buf = compute_gae(rew_buf, val_buf, done_buf, next_val)

        # ── PPO update ────────────────────────────────────────────────────────
        lr_now  = linear_lr(global_step, args.total_steps)
        ent_now = linear_ent(global_step, args.total_steps)
        pl, vl, ent, kl = ppo_update(
            model, optimizer,
            obs_buf, act_buf, logp_buf, adv_buf, ret_buf,
            lr_now, ent_now,
        )
        p_loss_log.append(pl); v_loss_log.append(vl)
        ent_log.append(ent);   kl_log.append(kl)
        update_num += 1

        # ── Periodic evaluation ───────────────────────────────────────────────
        steps_per_update = C.N_STEPS * args.n_envs
        if global_step % C.EVAL_EVERY < steps_per_update:
            mn, mx  = evaluate(model, n_ep=5)
            elapsed = (time.time() - t0) / 60
            sps     = global_step / (time.time() - t0)
            avg100  = np.mean(all_ep_scores[-100:]) if all_ep_scores else 0
            print(
                f"[{global_step:>9,}] eval mean={mn:.1f} max={mx} | "
                f"avg100={avg100:.1f} | lr={lr_now:.2e} | "
                f"ent={ent:.3f} kl={kl:.4f} | {elapsed:.1f}min {sps:.0f}sps"
            )
            eval_steps_log.append(global_step)
            eval_mean_log.append(mn)
            eval_max_log.append(mx)

            if mn > best_mean:
                best_mean = mn
                torch.save(model.state_dict(), best_model_path)
                print(f"  New best mean: {mn:.1f} — saved to {best_model_path}")

        # ── Periodic checkpoint ────────────────────────────────────────────────
        if global_step % C.SAVE_EVERY < steps_per_update and global_step > 0:
            ckpt_path = f"{C.CHECKPOINT_DIR}/ppo_ckpt_{global_step}.pth"
            torch.save({
                "step"     : global_step,
                "model"    : model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_mean": best_mean,
            }, ckpt_path)
            print(f"  Checkpoint saved -> {ckpt_path}")

        if update_num % 50 == 0:
            sps = global_step / (time.time() - t0)
            avg = np.mean(all_ep_scores[-100:]) if all_ep_scores else 0
            print(f"  update={update_num:>5} | step={global_step:>9,} | "
                  f"avg100={avg:.1f} | {sps:.0f} sps")

    vec_env.close()

    # ── Save final model ───────────────────────────────────────────────────────
    torch.save(model.state_dict(), final_model_path)
    print(f"\nTraining complete. Best mean score: {best_mean:.1f}")
    print(f"Final model saved -> {final_model_path}")

    # ── Training curves ────────────────────────────────────────────────────────
    plot_training_curves(
        all_ep_scores, p_loss_log, v_loss_log, ent_log, kl_log,
        eval_steps_log, eval_mean_log, eval_max_log,
        save_path=curves_path,
    )


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # The guard is mandatory: on Windows/macOS the 'spawn' start method
    # re-imports this file in every worker process — without the guard every
    # import would re-launch training, causing an infinite fork bomb.
    args = parse_args()
    train(args)
