"""
ppo/update.py
-------------
PPO clipped-objective update step.

Reference: Schulman et al., "Proximal Policy Optimization Algorithms",
arXiv:1707.06347.
"""

import numpy as np
import torch
import torch.nn.functional as F

import config as C


def ppo_update(
    model,
    optimizer,
    obs_buf:  np.ndarray,    # [T, N, obs_dim]
    act_buf:  np.ndarray,    # [T, N]
    logp_buf: np.ndarray,    # [T, N]
    adv_buf:  np.ndarray,    # [T, N]
    ret_buf:  np.ndarray,    # [T, N]
    lr:       float,
    ent_coef: float = C.ENT_COEF,
):
    """
    Run PPO_EPOCHS gradient steps over the rollout buffer in random mini-batches.

    Early-stops an epoch if mean approximate KL exceeds TARGET_KL to prevent
    destructively large policy updates.

    Returns
    -------
    (mean_policy_loss, mean_value_loss, mean_entropy, mean_kl)
    """
    # Flatten (T, N, ...) → (T*N, ...)
    B = obs_buf.shape[0] * obs_buf.shape[1]
    obs      = torch.tensor(obs_buf.reshape(B, -1),  dtype=torch.float32, device=C.DEVICE)
    acts     = torch.tensor(act_buf.flatten(),        dtype=torch.long,    device=C.DEVICE)
    logp_old = torch.tensor(logp_buf.flatten(),       dtype=torch.float32, device=C.DEVICE)
    adv      = torch.tensor(adv_buf.flatten(),        dtype=torch.float32, device=C.DEVICE)
    ret      = torch.tensor(ret_buf.flatten(),        dtype=torch.float32, device=C.DEVICE)

    # Normalise advantages — reduces gradient variance substantially
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    # Set learning rate for this update
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    p_losses, v_losses, entropies, kls = [], [], [], []

    for _ in range(C.PPO_EPOCHS):
        idxs = torch.randperm(B, device=C.DEVICE)

        for start in range(0, B, C.MINI_BATCH_SIZE):
            mb = idxs[start : start + C.MINI_BATCH_SIZE]
            if len(mb) < 4:
                continue

            dist, value  = model.get_dist(obs[mb])
            logp_new     = dist.log_prob(acts[mb])
            entropy      = dist.entropy().mean()

            ratio   = (logp_new - logp_old[mb]).exp()          # pi_new / pi_old
            clipped = torch.clamp(ratio, 1 - C.CLIP_EPS, 1 + C.CLIP_EPS)
            p_loss  = -torch.min(ratio * adv[mb], clipped * adv[mb]).mean()
            v_loss  = F.mse_loss(value, ret[mb])
            loss    = p_loss + C.VF_COEF * v_loss - ent_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
            optimizer.step()

            with torch.no_grad():
                kl = (logp_old[mb] - logp_new).mean().item()

            p_losses.append(p_loss.item())
            v_losses.append(v_loss.item())
            entropies.append(entropy.item())
            kls.append(kl)

        # Early stop if KL too large
        if kls and np.mean(kls) > C.TARGET_KL:
            break

    return (np.mean(p_losses), np.mean(v_losses),
            np.mean(entropies), np.mean(kls))
