"""
ppo/gae.py
----------
Generalized Advantage Estimation (GAE).

Reference: Schulman et al., "High-Dimensional Continuous Control Using
Generalized Advantage Estimation", arXiv:1506.02438.
"""

import numpy as np

import config as C


def compute_gae(
    rewards:    np.ndarray,   # [T, N]
    values:     np.ndarray,   # [T, N]
    dones:      np.ndarray,   # [T, N]  float: 1.0 = episode ended
    next_value: np.ndarray,   # [N]     value of state after last step
    gamma:      float = C.GAMMA,
    lam:        float = C.GAE_LAMBDA,
):
    """
    Compute advantages A_t and discounted returns R_t for a rollout buffer.

    A_t = sum_{k=0}^{T-t-1} (gamma * lambda)^k * delta_{t+k}
    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)

    Parameters
    ----------
    rewards, values, dones : arrays of shape [T, N_envs]
    next_value             : bootstrapped value for the state after the rollout

    Returns
    -------
    advantages : [T, N]
    returns    : [T, N]   (advantages + values, used as value regression targets)
    """
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float32)
    last_gae   = np.zeros(N,     dtype=np.float32)

    for t in reversed(range(T)):
        next_val     = next_value if t == T - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta        = rewards[t] + gamma * next_val * non_terminal - values[t]
        last_gae     = delta + gamma * lam * non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns
