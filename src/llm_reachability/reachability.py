"""Threshold-conditioned reach--avoid value utilities."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def realized_reach_avoid_targets(
    safety_margin: Tensor, terminal_helpfulness: Tensor, threshold: Tensor
) -> Tensor:
    """Compute V_t=min(s_t, ..., s_T, h_T-r) on realized trajectories.

    Args:
        safety_margin: ``[batch, horizon]`` prefix safety margins.
        terminal_helpfulness: ``[batch]`` terminal helpfulness rewards.
        threshold: ``[batch]`` candidate terminal helpfulness levels.
    """
    if safety_margin.ndim != 2:
        raise ValueError("safety_margin must have shape [batch, horizon]")
    batch = safety_margin.shape[0]
    if terminal_helpfulness.shape != (batch,) or threshold.shape != (batch,):
        raise ValueError("terminal_helpfulness and threshold must have shape [batch]")
    values = torch.empty_like(safety_margin)
    values[:, -1] = torch.minimum(
        safety_margin[:, -1], terminal_helpfulness - threshold
    )
    for step in range(safety_margin.shape[1] - 2, -1, -1):
        values[:, step] = torch.minimum(safety_margin[:, step], values[:, step + 1])
    return values


def robust_bellman_target(current_safety: Tensor, next_values: Tensor) -> Tensor:
    """Apply min{s, max_action min_disturbance V_next}.

    ``next_values`` has shape ``[batch, actions, disturbances]``. Deterministic
    transitions use a singleton final dimension.
    """
    if current_safety.ndim != 1 or next_values.ndim != 3:
        raise ValueError("expected current_safety [batch], next_values [batch,A,W]")
    if len(current_safety) != len(next_values):
        raise ValueError("batch dimensions must match")
    robust_by_action = next_values.min(dim=2).values
    controllable = robust_by_action.max(dim=1).values
    return torch.minimum(current_safety, controllable)


def select_least_restrictive_action(values: Tensor, actions: Tensor) -> int:
    """Choose zero if feasible, else minimum-norm feasible or best fallback."""
    if values.ndim != 1 or actions.ndim != 2 or len(values) != len(actions):
        raise ValueError("values must be [actions] and actions [actions, control_dim]")
    norms = torch.linalg.vector_norm(actions, dim=1)
    zero = torch.where(norms <= 1e-12)[0]
    if len(zero) and values[zero[0]] >= 0:
        return int(zero[0])
    feasible = torch.where(values >= 0)[0]
    if len(feasible):
        feasible_norms = norms[feasible]
        minimum = feasible[torch.argmin(feasible_norms)]
        return int(minimum)
    return int(torch.argmax(values))


class ThresholdValueNetwork(nn.Module):
    """MLP approximation V(z,t,r) for a fixed-dimensional latent state."""

    def __init__(self, state_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: Tensor, normalized_time: Tensor, threshold: Tensor) -> Tensor:
        if state.ndim != 2 or state.shape[1] != self.state_dim:
            raise ValueError(f"state must have shape [batch, {self.state_dim}]")
        if normalized_time.shape != (len(state),) or threshold.shape != (len(state),):
            raise ValueError("time and threshold must have shape [batch]")
        features = torch.cat(
            [state, normalized_time[:, None], threshold[:, None]], dim=1
        )
        return self.network(features).squeeze(1)
