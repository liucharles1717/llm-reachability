import numpy as np

from llm_reachability.metrics import (
    bootstrap_jacobian_interval,
    diagonal_dominance,
    fit_local_jacobian,
    pareto_mask,
)


def test_fit_local_jacobian_recovers_linear_map() -> None:
    controls = np.array([[-1, -1], [-1, 1], [0, 0], [1, -1], [1, 1]], dtype=float)
    expected = np.array([[2.0, 0.25], [-0.5, 3.0]])
    intercept = np.array([1.0, -2.0])
    rewards = controls @ expected.T + intercept
    actual, actual_intercept = fit_local_jacobian(controls, rewards)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual_intercept, intercept)


def test_pareto_mask_maximizes_all_objectives() -> None:
    values = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0.5], [1, 1]])
    np.testing.assert_array_equal(pareto_mask(values), [False, False, False, False, True])


def test_diagonal_dominance_by_control() -> None:
    jacobian = np.array([[4.0, 0.5], [1.0, 2.0]])
    np.testing.assert_allclose(diagonal_dominance(jacobian), [4.0, 4.0])


def test_bootstrap_jacobian_interval_contains_constant() -> None:
    expected = np.array([[2.0, 0.5], [-1.0, 3.0]])
    low, high = bootstrap_jacobian_interval(np.stack([expected] * 4), samples=100)
    np.testing.assert_allclose(low, expected)
    np.testing.assert_allclose(high, expected)
