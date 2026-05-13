"""
config.py
---------
Single source of truth for all hyperparameters and constants.
Edit here — every other module imports from this file.
"""

import torch

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Environment ────────────────────────────────────────────────────────────────
N_ENVS     = 4          # parallel workers (reduce if RAM is tight; 8 is ideal on 8+ cores)
FRAME_SKIP = 3          # action repeats per step
#   NOTE: SkipFrame wrapper conflicts with flappy-bird-gymnasium >= 0.4.0 when
#   called from the main process (obs freeze bug). Training uses SubprocVecEnv
#   which sidesteps the issue. Inference with evaluate.py defaults to skip=0.

# ── PPO rollout ────────────────────────────────────────────────────────────────
N_STEPS         = 1024   # steps per env per rollout  (batch = N_STEPS * N_ENVS)
PPO_EPOCHS      = 10     # gradient epochs over each rollout
MINI_BATCH_SIZE = 512    # SGD mini-batch size

# ── PPO loss ───────────────────────────────────────────────────────────────────
CLIP_EPS      = 0.2      # clip ratio epsilon
GAMMA         = 0.99     # discount factor
GAE_LAMBDA    = 0.95     # GAE lambda
ENT_COEF      = 0.05     # entropy bonus (start)
ENT_COEF_END  = 0.005    # entropy bonus (end — linear decay)
VF_COEF       = 0.5      # value-function loss weight
MAX_GRAD_NORM = 0.5      # gradient clipping norm
TARGET_KL     = 0.02     # early-stop PPO epochs when mean KL exceeds this

# ── Optimiser ──────────────────────────────────────────────────────────────────
LR_START = 3e-4
LR_END   = 1e-5          # linearly decay to this value

# ── Schedule ───────────────────────────────────────────────────────────────────
TOTAL_STEPS = 5_000_000  # total environment steps to train for
EVAL_EVERY  = 50_000     # run greedy evaluation every N env steps
SAVE_EVERY  = 200_000    # save a full checkpoint every N env steps

# ── Paths ──────────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints"
BEST_MODEL_PATH = f"{CHECKPOINT_DIR}/flappy_ppo_best.pth"

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
