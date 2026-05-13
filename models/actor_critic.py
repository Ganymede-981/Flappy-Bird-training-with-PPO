"""
models/actor_critic.py
-----------------------
Shared-backbone Actor-Critic network for PPO.

Architecture
------------
  Input (obs_dim=12)
       │
  Linear(obs_dim → 256) + Tanh    ┐
  Linear(256 → 256)     + Tanh    ┘  shared trunk
       │
  ┌────┴────┐
  Actor     Critic
  Linear    Linear
  (256→2)   (256→1)
  logits    V(s)

Why Tanh? Bounded activations keep PPO policy gradients more stable than
ReLU, especially during on-policy collection.
Why 256 hidden? Larger than typical DQN (128) because PPO updates fewer times
per sample, so the bigger network extracts more signal per rollout.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
        )
        self.actor  = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

        # Orthogonal initialisation — standard PPO practice
        for layer in self.shared:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0)
        nn.init.orthogonal_(self.actor.weight,  gain=0.01)  # small logits → uniform start
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.constant_(self.actor.bias,  0)
        nn.init.constant_(self.critic.bias, 0)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """Returns (logits, value)."""
        z = self.shared(x)
        return self.actor(z), self.critic(z).squeeze(-1)

    def get_dist(self, x: torch.Tensor):
        """Returns (Categorical distribution, value)."""
        logits, value = self.forward(x)
        return Categorical(logits=logits), value

    def get_action(self, x: torch.Tensor, deterministic: bool = False):
        """
        Sample (or take greedy) action.

        Returns
        -------
        action, log_prob, entropy, value
        """
        logits, value = self.forward(x)
        dist   = Categorical(logits=logits)
        action = dist.mode if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value
