# Flappy Bird — PPO

A clean, local-runnable implementation of **Proximal Policy Optimization (PPO)** trained on [FlappyBird-v0](https://github.com/markub3327/flappy-bird-gymnasium).  
The included checkpoint (`checkpoints/flappy_ppo_best.pth`) achieves **~100 pipes cleared per episode** on average.

---

## Project Structure

```
flappy-bird-ppo/
├── config.py          # All hyperparameters (single source of truth)
├── train.py           # Training entry point
├── evaluate.py        # Evaluation / visualisation entry point
├── requirements.txt
│
├── models/
│   └── actor_critic.py    # Shared-backbone Actor-Critic network (256-256 Tanh)
│
├── envs/
│   ├── wrappers.py        # SkipFrame wrapper + env factory
│   └── vec_env.py         # Cross-platform SubprocVecEnv (fork on Linux, spawn on Windows)
│
├── ppo/
│   ├── gae.py             # Generalized Advantage Estimation
│   ├── update.py          # PPO clipped-objective update
│   └── rewards.py         # Reward shaping + heuristic controller + warmup rollout
│
├── utils/
│   └── plotting.py        # Training curve visualisation
│
└── checkpoints/
    └── flappy_ppo_best.pth   # Pretrained weights (best mean eval score)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU (optional):** Install a CUDA-enabled PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) before running.

### 2. Watch the pretrained agent

```bash
python evaluate.py
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `checkpoints/flappy_ppo_best.pth` | Path to checkpoint |
| `--episodes` | `5` | Number of test episodes |
| `--no-render` | off | Headless benchmark |
| `--deterministic` | off | Greedy argmax policy |
| `--fps` | `60` | Rendering speed |
| `--record` | off | Save frames as `flappy_agent.gif` (needs `pillow`) |

### 3. Train from scratch

```bash
python train.py
```

| Flag | Default | Description |
|------|---------|-------------|
| `--n-envs` | `4` | Parallel environments (8 recommended on 8+ core machines) |
| `--total-steps` | `5000000` | Total training steps |
| `--resume` | — | Resume from a checkpoint `.pth` |
| `--no-warmup` | off | Skip heuristic pre-fill |

Checkpoints are saved to `checkpoints/` every 200 k steps.  
Training curves are plotted to `checkpoints/training_curves.png` at the end.

---

## Algorithm Details

| Component | Choice | Why |
|-----------|--------|-----|
| **Policy** | Categorical | Discrete action space (flap / no-flap) |
| **Network** | 256-256 Tanh shared trunk | Tanh keeps gradients stable in PPO |
| **Init** | Orthogonal | Standard PPO practice |
| **Advantage** | GAE (λ=0.95) | Reduces variance without high bias |
| **LR schedule** | Linear decay 3e-4 → 1e-5 | Stabilises late training |
| **Entropy** | Decaying 0.05 → 0.005 | Encourages early exploration |
| **Warmup** | Heuristic rollout (90 % rule-based) | Fast initial gradient |
| **Parallelism** | SubprocVecEnv (N=4–8) | Cross-platform, no shared-memory issues |

### Reward Shaping

| Term | Value | Purpose |
|------|-------|---------|
| Base | +1 / −1 | Pipe cleared / death |
| Pipe bonus | +1.5 | Extra incentive per pipe |
| Alignment | −0.02 × \|bird_y − gap_centre\| | Keep bird centred in gap |

---

## Known Quirk — Frame-Skip & `flappy-bird-gymnasium >= 0.4.0`

The agent was trained with **frame-skip = 3** inside worker subprocesses (no bug).  
When `SkipFrame` is applied in the **main process** (e.g. for local inference), the library freezes the observation at the initial value, making the agent appear to score 0–3 pipes.

**Fix:** `evaluate.py` defaults to `--frame-skip 0`, which gives the correct live observations and restores full performance (~100 pipes).

---

## Results

| Metric | Value |
|--------|-------|
| Mean score (50 episodes, stochastic) | ~72 pipes |
| Max score observed | 208+ pipes |
| Training steps | 5 M |
| Training time (RTX / T4 GPU) | ~1 hr |

---

## License

MIT
