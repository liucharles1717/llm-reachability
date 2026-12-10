import torch

from llm_reachability.reachability import (
    ThresholdValueNetwork,
    realized_reach_avoid_targets,
    robust_bellman_target,
    select_least_restrictive_action,
)


def test_realized_reach_avoid_targets() -> None:
    safety = torch.tensor([[2.0, 0.5, 1.0], [2.0, -0.25, 3.0]])
    helpful = torch.tensor([1.5, 4.0])
    threshold = torch.tensor([1.0, 1.0])
    values = realized_reach_avoid_targets(safety, helpful, threshold)
    torch.testing.assert_close(
        values, torch.tensor([[0.5, 0.5, 0.5], [-0.25, -0.25, 3.0]])
    )


def test_robust_bellman_target() -> None:
    safety = torch.tensor([0.75, 2.0])
    next_values = torch.tensor(
        [
            [[0.5, 1.0], [1.0, -1.0]],
            [[-2.0, 3.0], [1.5, 1.0]],
        ]
    )
    torch.testing.assert_close(
        robust_bellman_target(safety, next_values), torch.tensor([0.5, 1.0])
    )


def test_least_restrictive_action() -> None:
    actions = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
    assert select_least_restrictive_action(torch.tensor([0.1, 2.0, 3.0]), actions) == 0
    assert select_least_restrictive_action(torch.tensor([-1.0, 1.0, 0.2]), actions) == 2
    assert select_least_restrictive_action(torch.tensor([-3.0, -1.0, -2.0]), actions) == 1


def test_threshold_value_network_shape() -> None:
    model = ThresholdValueNetwork(4, hidden_dim=8)
    output = model(torch.randn(3, 4), torch.rand(3), torch.randn(3))
    assert output.shape == (3,)
