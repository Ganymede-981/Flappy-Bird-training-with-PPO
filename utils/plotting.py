"""
utils/plotting.py
-----------------
Training-curve visualisation helpers.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def smooth(arr, window: int = 100) -> np.ndarray:
    """Moving-average smoothing."""
    arr = np.array(arr)
    if len(arr) <= window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def plot_training_curves(
    ep_scores,
    p_loss_log,
    v_loss_log,
    ent_log,
    kl_log,
    eval_steps_log,
    eval_mean_log,
    eval_max_log,
    save_path: str = "training_curves.png",
):
    """
    Plot and save the six standard PPO training curves:
      - Episode score (smoothed rolling average)
      - Greedy eval score (mean and max)
      - Policy loss
      - Value loss
      - Entropy
      - KL divergence
    """
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("Flappy Bird — PPO Training Curves", fontsize=14, fontweight="bold")

    # ── Episode score ──────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(ep_scores, alpha=0.15, color="steelblue")
    ax.plot(smooth(ep_scores), color="steelblue", lw=2)
    ax.axhline(100, color="red", ls="--", alpha=0.5, label="Target 100")
    ax.set_title("Episode Score (pipes cleared)")
    ax.set_xlabel("Episode")
    ax.legend(fontsize=8)

    # ── Greedy eval score ──────────────────────────────────────────────────────
    ax = axes[0, 1]
    if eval_steps_log:
        ax.plot(eval_steps_log, eval_mean_log, "o-",  color="green", label="Mean (5 ep)")
        ax.plot(eval_steps_log, eval_max_log,  "s--", color="red",   label="Max")
        ax.axhline(100, color="orange", ls="--", alpha=0.5, label="Target")
        ax.legend(fontsize=8)
    ax.set_title("Greedy Eval Score")
    ax.set_xlabel("Step")

    # ── Policy loss ────────────────────────────────────────────────────────────
    ax = axes[0, 2]
    ax.plot(p_loss_log, alpha=0.2, color="purple")
    ax.plot(smooth(p_loss_log, 20), color="purple", lw=2)
    ax.set_title("Policy Loss")
    ax.set_xlabel("Update")

    # ── Value loss ─────────────────────────────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(v_loss_log, alpha=0.2, color="darkorange")
    ax.plot(smooth(v_loss_log, 20), color="darkorange", lw=2)
    ax.set_title("Value Loss (MSE)")
    ax.set_xlabel("Update")

    # ── Entropy ────────────────────────────────────────────────────────────────
    ax = axes[1, 1]
    ax.plot(ent_log, alpha=0.2, color="teal")
    ax.plot(smooth(ent_log, 20), color="teal", lw=2)
    ax.set_title("Entropy (Exploration)")
    ax.set_xlabel("Update")

    # ── KL divergence ─────────────────────────────────────────────────────────
    ax = axes[1, 2]
    ax.plot(kl_log, alpha=0.2, color="crimson")
    ax.plot(smooth(kl_log, 20), color="crimson", lw=2)
    from config import TARGET_KL
    ax.axhline(TARGET_KL, color="gray", ls="--", alpha=0.5,
               label=f"Target KL={TARGET_KL}")
    ax.legend(fontsize=8)
    ax.set_title("KL Divergence")
    ax.set_xlabel("Update")

    plt.tight_layout()
    out = Path(save_path)
    plt.savefig(out, dpi=150)
    print(f"[plot] Saved -> {out.resolve()}")
    plt.show()
