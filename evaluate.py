import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate / visualise Flappy Bird PPO agent")
    p.add_argument("--model", default="checkpoints/flappy_ppo_best.pth", help="Path to .pth checkpoint (state-dict or full checkpoint dict)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--no-render", action="store_true", help="Headless mode - no pygame window")
    p.add_argument("--deterministic", action="store_true", help="Greedy argmax policy (usually higher scores)")
    p.add_argument("--fps", type=int, default=60, help="Rendering FPS (lower = slower / easier to watch)")
    p.add_argument("--record", action="store_true", help="Capture frames and save as flappy_agent.gif (needs pillow)")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--frame-skip", type=int, default=0, help="Frame-skip (default 0, see docstring)")
    return p.parse_args()


def main():
    args = parse_args()

    MODEL_PATH = Path(args.model)
    FRAME_SKIP = args.frame_skip
    RENDER_MODE = None if args.no_render else "human"
    DETERMINISTIC = args.deterministic

    import config as C
    DEVICE = C.DEVICE

    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_PATH}")
    print(f"Episodes: {args.episodes}")
    print(f"Policy: {'deterministic' if DETERMINISTIC else 'stochastic'}")
    print(f"Render: {not args.no_render}")
    print(f"Frame-skip: {FRAME_SKIP} ({'DISABLED' if FRAME_SKIP == 0 else 'ACTIVE'})")
    if FRAME_SKIP > 0:
        print("WARNING: frame-skip > 0 may freeze observations in")
        print("flappy-bird-gymnasium >= 0.4.0.  Use default (0) locally.")
    print()

    try:
        import gymnasium as gym
        import flappy_bird_gymnasium 
    except ImportError:
        sys.exit("ERROR: pip install flappy-bird-gymnasium gymnasium")

    from envs.wrappers import SkipFrame
    from models import ActorCritic

    def make_env(seed=0, render_mode=None):
        env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=render_mode)
        if FRAME_SKIP > 0:
            env = SkipFrame(env, skip=FRAME_SKIP)
        env.reset(seed=seed)
        return env

    _env = make_env(seed=0)
    OBS_DIM   = _env.observation_space.shape[0]
    N_ACTIONS = _env.action_space.n
    _env.close()
    print(f"OBS_DIM={OBS_DIM}  N_ACTIONS={N_ACTIONS}")

    if not MODEL_PATH.exists():
        sys.exit(f"ERROR: checkpoint not found: {MODEL_PATH}")

    raw = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    if isinstance(raw, dict) and "model" in raw:
        state_dict = raw["model"]
        print(f"Full checkpoint - step={raw.get('step','?')} best_mean={raw.get('best_mean','?')}")
    else:
        state_dict = raw

    model = ActorCritic(OBS_DIM, N_ACTIONS).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n")

    frames = []

    def maybe_grab_frame():
        if not args.record:
            return
        try:
            import pygame
            surf = pygame.display.get_surface()
            if surf is not None:
                arr = pygame.surfarray.array3d(surf)
                frames.append(np.transpose(arr, (1, 0, 2)))
        except Exception:
            pass

    scores, step_counts, ep_times = [], [], []
    env = make_env(seed=args.seed, render_mode=RENDER_MODE)

    print(f"{'Ep':>4} {'Score':>6} {'Steps':>7} {'Time':>7} Value@start")

    frame_period = 1.0 / args.fps

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False; score = 0; steps = 0
        t_start = time.time()

        with torch.no_grad():
            s = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            _, v0 = model.forward(s)
            v0 = v0.item()

        while not done and steps < 500_000:
            step_t = time.time()

            with torch.no_grad():
                s = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                action, _, _, _ = model.get_action(s, deterministic=DETERMINISTIC)

            obs, _, term, trunc, info = env.step(int(action.item()))
            done  = term or trunc
            score = info.get("score", score)
            steps += 1

            maybe_grab_frame()

            if RENDER_MODE == "human":
                wait = frame_period - (time.time() - step_t)
                if wait > 0:
                    time.sleep(wait)

        ep_time = time.time() - t_start
        scores.append(score)
        step_counts.append(steps)
        ep_times.append(ep_time)
        print(f"  {ep:>4}  {score:>6}  {steps:>7}  {ep_time:>6.1f}s  V={v0:.3f}")

    env.close()

    print(f"Episodes : {args.episodes}")
    print(f"Mean score : {np.mean(scores):.2f}")
    print(f"Std score : {np.std(scores):.2f}")
    print(f"Max score : {int(np.max(scores))}")
    print(f"Min score : {int(np.min(scores))}")
    print(f"Mean steps : {np.mean(step_counts):.0f}")
    print(f"Mean time : {np.mean(ep_times):.1f}s / episode")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.suptitle(
            f"{args.episodes} test episodes\n"
            f"model: {MODEL_PATH.name} | policy: {'deterministic' if DETERMINISTIC else 'stochastic'}",
            fontsize=11,
        )

        ax = axes[0]
        ax.bar(range(1, args.episodes + 1), scores, color="steelblue", alpha=0.85)
        ax.axhline(np.mean(scores), color="red", ls="--", lw=1.5,
                   label=f"mean={np.mean(scores):.1f}")
        ax.set_xlabel("Episode"); ax.set_ylabel("Pipes cleared"); ax.legend()
        ax.set_title("Score per episode")

        ax = axes[1]
        ax.hist(scores, bins=max(5, int(np.max(scores)) + 1),
                color="steelblue", alpha=0.85, edgecolor="white")
        ax.axvline(np.mean(scores), color="red", ls="--", lw=1.5,
                   label=f"mean={np.mean(scores):.1f}")
        ax.set_xlabel("Score"); ax.set_ylabel("Frequency"); ax.legend()
        ax.set_title("Score distribution")

        plt.tight_layout()
        out = Path("eval_results.png")
        plt.savefig(out, dpi=130)
        print(f"Plot saved {out.resolve()}")
        plt.show()
    except ImportError:
        print("matplotlib not installed, skipping plot.")
    if args.record and frames:
        try:
            from PIL import Image

            gif = Path("flappy_agent.gif")
            pil = [Image.fromarray(f) for f in frames]
            step_gif = max(1, len(pil) // 500)
            pil = pil[::step_gif]
            pil[0].save(gif, save_all=True, append_images=pil[1:],
                        loop=0, duration=int(1000 / args.fps))
            print(f"GIF saved {gif.resolve()} ({len(pil)} frames)")
        except ImportError:
            print("[warn] pip install pillow  for GIF export")
        except Exception as e:
            print(f"[warn] GIF export failed: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
