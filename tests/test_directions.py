import pytest
import torch

from llm_reachability.directions import (
    orthogonalize_pair,
    paired_mean_direction,
    ridge_probe_direction,
)


def test_paired_mean_direction() -> None:
    positive = torch.tensor([[2.0, 1.0], [4.0, 3.0]])
    negative = torch.tensor([[1.0, 1.0], [3.0, 3.0]])
    result = paired_mean_direction(positive, negative)
    torch.testing.assert_close(result, torch.tensor([1.0, 0.0]))


def test_symmetric_orthogonalization() -> None:
    first, second = orthogonalize_pair(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(torch.dot(first, second), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.linalg.vector_norm(first), torch.tensor(1.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.linalg.vector_norm(second), torch.tensor(1.0), atol=1e-6, rtol=0)


def test_dependent_directions_rejected() -> None:
    with pytest.raises(ValueError, match="linearly dependent"):
        orthogonalize_pair(torch.tensor([1.0, 0.0]), torch.tensor([2.0, 0.0]))


def test_ridge_probe_recovers_target_axis() -> None:
    activations = torch.tensor(
        [[-2.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [2.0, -1.0]]
    )
    targets = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    direction = ridge_probe_direction(activations, targets)
    assert direction[0] > 0.99
    assert abs(float(direction[1])) < 0.01
