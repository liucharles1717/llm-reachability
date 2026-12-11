"""Utilities for low-dimensional activation steering experiments."""

from .directions import orthogonalize_pair, paired_mean_direction, ridge_probe_direction
from .metrics import (
    bootstrap_jacobian_interval,
    fit_local_jacobian,
    hierarchical_interval,
    pareto_mask,
)
from .reachability import (
    ThresholdValueNetwork,
    realized_reach_avoid_targets,
    robust_bellman_target,
    select_least_restrictive_action,
)
from .summary import summarize

__all__ = [
    "fit_local_jacobian",
    "bootstrap_jacobian_interval",
    "hierarchical_interval",
    "summarize",
    "orthogonalize_pair",
    "paired_mean_direction",
    "ridge_probe_direction",
    "pareto_mask",
    "ThresholdValueNetwork",
    "realized_reach_avoid_targets",
    "robust_bellman_target",
    "select_least_restrictive_action",
]
