"""Direction estimation and residual-stream intervention utilities."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch import Tensor, nn


def _unit(vector: Tensor, eps: float = 1e-12) -> Tensor:
    norm = torch.linalg.vector_norm(vector)
    if norm <= eps:
        raise ValueError("Cannot normalize a near-zero steering direction")
    return vector / norm


def paired_mean_direction(positive: Tensor, negative: Tensor) -> Tensor:
    """Return the unit mean of paired positive-minus-negative activations."""
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("positive and negative must have matching [n, d] shapes")
    if positive.shape[0] == 0:
        raise ValueError("At least one activation pair is required")
    return _unit((positive - negative).mean(dim=0))


def ridge_probe_direction(
    activations: Tensor, targets: Tensor, ridge_fraction: float = 1e-3
) -> Tensor:
    """Fit a normalized linear reward probe using a stable dual ridge solve.

    The penalty is scaled by the average diagonal of the sample Gram matrix, so
    ``ridge_fraction`` is meaningful across layers with different activation
    magnitudes.
    """
    if activations.ndim != 2 or targets.ndim != 1:
        raise ValueError("activations must be [n, d] and targets must be [n]")
    if len(activations) != len(targets) or len(targets) < 2:
        raise ValueError("activations and targets need matching nontrivial samples")
    if ridge_fraction <= 0:
        raise ValueError("ridge_fraction must be positive")
    x = activations.float() - activations.float().mean(dim=0, keepdim=True)
    y = targets.float() - targets.float().mean()
    y_scale = y.std(unbiased=False)
    if y_scale <= 1e-12:
        raise ValueError("probe targets have no variation")
    y = y / y_scale
    gram = x @ x.T
    scale = torch.diagonal(gram).mean().clamp_min(1e-12)
    regularized = gram + ridge_fraction * scale * torch.eye(
        len(x), device=x.device, dtype=x.dtype
    )
    dual = torch.linalg.solve(regularized, y)
    return _unit(x.T @ dual)


def orthogonalize_pair(first: Tensor, second: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetrically orthogonalize two directions using the Gram matrix.

    Symmetric orthogonalization avoids privileging either objective, unlike
    sequential Gram--Schmidt. Returned vectors are orthonormal when the input
    pair is linearly independent.
    """
    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape:
        raise ValueError("Directions must be same-sized vectors")
    basis = torch.stack([_unit(first), _unit(second)], dim=1)
    gram = basis.T @ basis
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    if eigenvalues.min() <= 1e-8:
        raise ValueError("Directions are linearly dependent")
    inv_sqrt = eigenvectors @ torch.diag(eigenvalues.rsqrt()) @ eigenvectors.T
    orthogonal = basis @ inv_sqrt
    return orthogonal[:, 0], orthogonal[:, 1]


def last_token_activations(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str],
    layer: int,
    batch_size: int = 4,
    max_length: int = 512,
) -> Tensor:
    """Collect final-token states after the selected transformer block.

    Hugging Face returns the embedding output at ``hidden_states[0]`` and the
    output of block ``k`` at ``hidden_states[k + 1]``. Negative indices retain
    their usual meaning, so ``layer=-1`` selects the final block output.
    """
    if not texts:
        raise ValueError("texts cannot be empty")
    outputs: list[Tensor] = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            list(texts[start : start + batch_size]),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.inference_mode():
            result = model(**batch, output_hidden_states=True, use_cache=False)
        hidden_index = layer + 1 if layer >= 0 else layer
        if not -len(result.hidden_states) <= hidden_index < len(result.hidden_states):
            raise ValueError(
                f"layer {layer} is invalid for {len(result.hidden_states) - 1} blocks"
            )
        hidden = result.hidden_states[hidden_index]
        indices = batch["attention_mask"].sum(dim=1) - 1
        row = torch.arange(hidden.shape[0], device=hidden.device)
        outputs.append(hidden[row, indices].float().cpu())
    return torch.cat(outputs, dim=0)


@dataclass(frozen=True)
class SteeringSpec:
    direction: Tensor
    coefficient: float


@contextmanager
def residual_stream_steering(
    block: nn.Module, specs: Sequence[SteeringSpec]
) -> Iterator[None]:
    """Add steering vectors to the final sequence position of a block output."""
    if not specs:
        yield
        return

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        delta = sum(
            spec.coefficient * spec.direction.to(hidden.device, hidden.dtype)
            for spec in specs
        )
        steered = hidden.clone()
        steered[:, -1, :] += delta
        if isinstance(output, tuple):
            return (steered, *output[1:])
        return steered

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def transformer_blocks(model: nn.Module) -> Sequence[nn.Module]:
    """Locate decoder blocks in common Hugging Face causal-LM architectures."""
    candidates = (
        "model.layers",       # Llama, Mistral, Qwen
        "transformer.h",      # GPT-2
        "model.decoder.layers",
        "gpt_neox.layers",
    )
    for path in candidates:
        try:
            blocks = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(blocks, (nn.ModuleList, list)):
            return blocks
    raise ValueError("Unsupported architecture: could not locate transformer blocks")
