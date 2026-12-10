"""Utilities for low-dimensional activation steering experiments."""

from .directions import orthogonalize_pair, paired_mean_direction, ridge_probe_direction
from .metrics import bootstrap_jacobian_interval, fit_local_jacobian, pareto_mask
from .reachability import (
    ThresholdValueNetwork,
    realized_reach_avoid_targets,
    robust_bellman_target,
    select_least_restrictive_action,
)

__all__ = [
    "fit_local_jacobian",
    "bootstrap_jacobian_interval",
    "orthogonalize_pair",
    "paired_mean_direction",
    "ridge_probe_direction",
    "pareto_mask",
    "ThresholdValueNetwork",
    "realized_reach_avoid_targets",
    "robust_bellman_target",
    "select_least_restrictive_action",
]
