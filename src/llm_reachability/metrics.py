"""Metrics for two-objective controllability and Pareto analysis."""

from __future__ import annotations

import numpy as np


def fit_local_jacobian(
    controls: np.ndarray, rewards: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit rewards = intercept + controls @ J.T by least squares.

    Args:
        controls: Array with shape [n, 2], columns (safe, helpful).
        rewards: Array with shape [n, 2], columns (safe, helpful).

    Returns:
        A 2x2 Jacobian and a two-element intercept.
    """
    controls = np.asarray(controls, dtype=float)
    rewards = np.asarray(rewards, dtype=float)
    if controls.ndim != 2 or controls.shape[1] != 2:
        raise ValueError("controls must have shape [n, 2]")
    if rewards.shape != controls.shape:
        raise ValueError("rewards must have shape [n, 2]")
    design = np.column_stack([np.ones(len(controls)), controls])
    coefficients, *_ = np.linalg.lstsq(design, rewards, rcond=None)
    return coefficients[1:].T, coefficients[0]


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Return mask for points not dominated when every objective is maximized."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("values must have shape [n, objectives]")
    mask = np.ones(len(values), dtype=bool)
    for index, point in enumerate(values):
        dominated = np.all(values >= point, axis=1) & np.any(values > point, axis=1)
        mask[index] = not dominated.any()
    return mask


def diagonal_dominance(jacobian: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Intended-effect to cross-effect ratio for each control column."""
    jacobian = np.asarray(jacobian, dtype=float)
    if jacobian.shape != (2, 2):
        raise ValueError("jacobian must be 2x2")
    return np.array(
        [
            abs(jacobian[0, 0]) / (abs(jacobian[1, 0]) + eps),
            abs(jacobian[1, 1]) / (abs(jacobian[0, 1]) + eps),
        ]
    )


def bootstrap_jacobian_interval(
    jacobians: np.ndarray,
    *,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap a confidence interval over prompt-level Jacobians."""
    jacobians = np.asarray(jacobians, dtype=float)
    if jacobians.ndim != 3 or jacobians.shape[1:] != (2, 2):
        raise ValueError("jacobians must have shape [prompts, 2, 2]")
    if len(jacobians) < 2:
        raise ValueError("at least two prompt-level Jacobians are required")
    if not 0 < confidence < 1 or samples < 1:
        raise ValueError("confidence must be in (0, 1) and samples must be positive")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(jacobians), size=(samples, len(jacobians)))
    means = jacobians[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    return np.quantile(means, tail, axis=0), np.quantile(means, 1 - tail, axis=0)


def hierarchical_interval(
    runs: list[np.ndarray], samples: int = 4000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap runs and prompts, preserving the two-level experiment design."""
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, 2, 2), dtype=float)
    for draw in range(samples):
        selected = rng.integers(0, len(runs), size=len(runs))
        run_means = []
        for run_index in selected:
            run = runs[run_index]
            prompt_indices = rng.integers(0, len(run), size=len(run))
            run_means.append(run[prompt_indices].mean(axis=0))
        draws[draw] = np.mean(run_means, axis=0)
    return np.quantile(draws, 0.025, axis=0), np.quantile(draws, 0.975, axis=0)
