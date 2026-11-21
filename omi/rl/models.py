"""PyTorch Actor-Critic and Self-Supervised World Model (ICM + Partner Predictor).

CleanRL-inspired compact architectures that support both discrete Gymnasium
and continuous MuJoCo action spaces while decomposing surprise into:
  1. dynamics_surprise: forward-model prediction error (world/physics shifted)
  2. partner_surprise: user-action prediction error (user acted unexpectedly)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class OmiActorCritic(nn.Module):
    """Compact MLP Actor-Critic supporting discrete or continuous control."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        is_continuous: bool = False,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.is_continuous = is_continuous

        self.backbone = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.actor_head = _ortho_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        self.critic_head = _ortho_init(nn.Linear(hidden_dim, 1), std=1.0)
        if is_continuous:
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            self.register_parameter("log_std", None)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.backbone(obs)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.backbone(obs)
        value = self.critic_head(hidden).squeeze(-1)

        if self.is_continuous:
            mean = torch.tanh(self.actor_head(hidden))
            std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5)).expand_as(mean)
            dist = Normal(mean, std)
            if action is None:
                action = mean if deterministic else torch.clamp(dist.sample(), -1.0, 1.0)
            log_prob = dist.log_prob(action).sum(-1)
            entropy = dist.entropy().sum(-1)
            return action, log_prob, entropy, value

        logits = self.actor_head(hidden)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


class SelfSupervisedWorldModel(nn.Module):
    """Self-supervised forward dynamics + partner-action prediction module.

    Trained purely from interaction transitions without any external labels:
      - ``forward_net`` predicts the latent next state ``phi(s_{t+1})`` from
        ``(phi(s_t), a_omi, a_user)``. High error signals novel states (intrinsic
        curiosity) or a mid-episode dynamics/physics shift.
      - ``partner_net`` predicts the user's next action from ``phi(s_t)``. High
        error signals unexpected partner behavior, triggering proactive dialogue.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        is_continuous: bool = False,
        latent_dim: int = 32,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.is_continuous = is_continuous
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        # Predict next latent state given current latent + omi_action + user_action
        self.forward_net = nn.Sequential(
            nn.Linear(latent_dim + 2 * action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        # Predict partner's action from current latent state alone
        self.partner_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.is_continuous:
            return action.float()
        return F.one_hot(action.long(), num_classes=self.action_dim).float()

    def forward_losses(
        self,
        obs: torch.Tensor,
        omi_action: torch.Tensor,
        user_action: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-sample (dynamics_error, partner_error) tensors."""
        z = self.encoder(obs)
        z_next_target = self.encoder(next_obs).detach()

        a_omi = self.encode_action(omi_action)
        a_user = self.encode_action(user_action)

        z_next_pred = self.forward_net(torch.cat([z, a_omi, a_user], dim=-1))
        dynamics_err = F.mse_loss(z_next_pred, z_next_target, reduction="none").mean(dim=-1)

        partner_out = self.partner_net(z)
        if self.is_continuous:
            partner_err = F.mse_loss(torch.tanh(partner_out), user_action.float(), reduction="none").mean(dim=-1)
        else:
            ce = F.cross_entropy(partner_out, user_action.long(), reduction="none")
            # Normalize cross-entropy by log(K) so 1.0 corresponds to uniform ignorance
            partner_err = ce / float(np.log(max(2, self.action_dim)))

        return dynamics_err, partner_err
