"""Stable prediction score contract for the v1 baseline model (#1197).

:class:`~astroml.models.gcn.GCN` emits log-probabilities. Callers that want
per-node class probabilities should use :func:`predict_node_scores`, which
returns a :class:`NodeScores` object. Its layout is fixed by
:data:`PREDICTION_SCORE_CONTRACT_VERSION`:

* ``probabilities`` is a ``float32`` tensor of shape ``[N, C]``.
* every value is finite and in ``[0, 1]``.
* every row sums to 1 within :data:`ROW_SUM_TOLERANCE`.
* the call runs in evaluation mode, without gradients, and restores the
  model's previous training flag.

Inputs are checked with :func:`astroml.models.graph_input.prepare_graph_input`
first, so bad features or edge indices fail with the same messages as
training. A model whose output is not log-probabilities (for example raw
logits) is rejected with ``ValueError`` rather than returned as if it were
valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from astroml.models.graph_input import prepare_graph_input

PREDICTION_SCORE_CONTRACT_VERSION = 1
"""Version of the score layout described in this module. Bump it on any change to the fields
or to the guarantees above."""

ROW_SUM_TOLERANCE = 1e-4
"""Maximum allowed distance of each row sum from 1."""


@dataclass(frozen=True)
class NodeScores:
    """Per-node class probabilities produced by :func:`predict_node_scores`.

    Attributes:
        probabilities: ``[N, C]`` float32 tensor, values in ``[0, 1]``, rows sum to 1.
        contract_version: :data:`PREDICTION_SCORE_CONTRACT_VERSION` at creation time.
    """

    probabilities: torch.Tensor
    contract_version: int = PREDICTION_SCORE_CONTRACT_VERSION

    @property
    def num_nodes(self) -> int:
        return int(self.probabilities.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.probabilities.shape[1])

    def predicted_labels(self) -> torch.Tensor:
        """Most probable class per node, ``[N]`` long tensor. Ties go to the lower index."""
        return torch.argmax(self.probabilities, dim=1)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form: the probabilities as nested lists plus the contract version."""
        return {
            "contract_version": self.contract_version,
            "num_nodes": self.num_nodes,
            "num_classes": self.num_classes,
            "probabilities": self.probabilities.tolist(),
        }


def validate_probabilities(probabilities: torch.Tensor, num_nodes: int, num_classes: int) -> None:
    """Raise ``ValueError`` unless *probabilities* satisfies the score contract.

    Args:
        probabilities: Candidate ``[N, C]`` tensor.
        num_nodes: Required ``N``.
        num_classes: Required ``C``.
    """
    if probabilities.dim() != 2 or tuple(probabilities.shape) != (num_nodes, num_classes):
        raise ValueError(
            f"probabilities must have shape ({num_nodes}, {num_classes}), "
            f"got {tuple(probabilities.shape)}"
        )
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities contain NaN or infinite values")
    if probabilities.numel() and (
        bool((probabilities < 0).any()) or bool((probabilities > 1).any())
    ):
        raise ValueError("probabilities must lie in [0, 1]")
    row_sums = probabilities.sum(dim=1)
    if probabilities.numel() and bool(((row_sums - 1).abs() > ROW_SUM_TOLERANCE).any()):
        raise ValueError(
            "each row of probabilities must sum to 1; the model output is not "
            "log-probabilities (did it return raw logits?)"
        )


def predict_node_scores(model: torch.nn.Module, x: Any, edge_index: Any) -> NodeScores:
    """Run *model* on a graph and return validated per-node class probabilities.

    Args:
        model: A model whose forward returns ``[N, C]`` log-probabilities, such as
            :class:`~astroml.models.gcn.GCN`.
        x: Node features ``[N, F]``, floating point, finite.
        edge_index: COO edges ``[2, E]`` with ids in ``[0, N)``. May be empty.

    Returns:
        :class:`NodeScores` for all ``N`` nodes.

    Raises:
        ValueError: If the inputs fail :func:`prepare_graph_input`, or the output
            does not satisfy the contract (wrong shape, non-finite, outside
            ``[0, 1]``, or rows that do not sum to 1).
    """
    prepared = prepare_graph_input(x, edge_index)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(prepared.x, prepared.edge_index)
    finally:
        model.train(was_training)

    if not isinstance(output, torch.Tensor) or output.dim() != 2:
        raise ValueError("model must return a 2-D [N, C] tensor")
    num_nodes, num_classes = prepared.num_nodes, int(output.shape[1])
    if output.shape[0] != num_nodes:
        raise ValueError(
            f"model returned {output.shape[0]} rows for {num_nodes} nodes; expected one per node"
        )

    output = output.detach()
    if bool((output > 1e-6).any()):
        # Log-probabilities are never above 0. Raw logits usually are.
        raise ValueError(
            "model output is not log-probabilities: found values above 0 "
            "(did it return raw logits?)"
        )
    probabilities = torch.exp(output).to(torch.float32)
    validate_probabilities(probabilities, num_nodes, num_classes)
    return NodeScores(probabilities=probabilities)
