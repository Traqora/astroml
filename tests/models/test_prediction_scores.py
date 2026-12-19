"""Tests for the v1 prediction score contract (#1197)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from astroml.models.prediction_scores import (
    PREDICTION_SCORE_CONTRACT_VERSION,
    NodeScores,
    predict_node_scores,
    validate_probabilities,
)


class _LogProbModel(nn.Module):
    """Returns fixed log-probabilities, so the expected output is known exactly."""

    def __init__(self, log_probs: torch.Tensor) -> None:
        super().__init__()
        self.log_probs = log_probs
        self.dropout = nn.Dropout(0.5)  # present so train/eval mode is observable

    def forward(self, x, edge_index):
        return self.log_probs


class _LogitsModel(nn.Module):
    """Returns raw logits, which the contract must reject."""

    def forward(self, x, edge_index):
        return torch.tensor([[2.0, -1.0], [0.5, 0.5]])


def _x(n: int) -> torch.Tensor:
    return torch.ones(n, 3)


def _edges() -> torch.Tensor:
    return torch.tensor([[0, 1], [1, 0]])


def test_probabilities_are_exp_of_the_model_log_probabilities():
    probs = torch.tensor([[0.2, 0.8], [0.6, 0.4], [0.5, 0.5]])
    model = _LogProbModel(torch.log(probs))

    scores = predict_node_scores(model, _x(3), _edges())

    assert scores.probabilities.shape == (3, 2)
    assert torch.allclose(scores.probabilities, probs, atol=1e-6)
    assert scores.probabilities.dtype == torch.float32


def test_contract_version_is_recorded():
    scores = predict_node_scores(_LogProbModel(torch.log(torch.full((2, 2), 0.5))), _x(2), _edges())
    assert scores.contract_version == PREDICTION_SCORE_CONTRACT_VERSION == 1


def test_rows_sum_to_one_and_values_lie_in_unit_interval():
    probs = torch.tensor([[0.1, 0.9], [0.3, 0.7]])
    scores = predict_node_scores(_LogProbModel(torch.log(probs)), _x(2), _edges())
    assert torch.allclose(scores.probabilities.sum(dim=1), torch.ones(2), atol=1e-6)
    assert bool(((scores.probabilities >= 0) & (scores.probabilities <= 1)).all())


def test_model_is_restored_to_its_previous_mode_and_no_grad_is_kept():
    model = _LogProbModel(torch.log(torch.full((2, 2), 0.5)))
    model.train()
    scores = predict_node_scores(model, _x(2), _edges())
    assert model.training is True
    assert scores.probabilities.requires_grad is False


def test_repeated_calls_are_identical_even_with_dropout_in_the_model():
    model = _LogProbModel(torch.log(torch.tensor([[0.3, 0.7], [0.9, 0.1]])))
    first = predict_node_scores(model, _x(2), _edges())
    second = predict_node_scores(model, _x(2), _edges())
    assert torch.equal(first.probabilities, second.probabilities)


def test_raw_logits_are_rejected_not_returned_as_scores():
    with pytest.raises(ValueError, match="log-probabilities"):
        predict_node_scores(_LogitsModel(), _x(2), _edges())


def test_wrong_number_of_output_rows_is_rejected():
    model = _LogProbModel(torch.log(torch.full((1, 2), 0.5)))
    with pytest.raises(ValueError, match="rows"):
        predict_node_scores(model, _x(2), _edges())


def test_non_finite_features_are_rejected_before_the_model_runs():
    x = _x(2)
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        predict_node_scores(_LogProbModel(torch.zeros(2, 2)), x, _edges())


def test_out_of_range_edge_index_is_rejected_before_the_model_runs():
    bad_edges = torch.tensor([[0, 5], [1, 0]])
    with pytest.raises(ValueError):
        predict_node_scores(_LogProbModel(torch.zeros(2, 2)), _x(2), bad_edges)


def test_validate_probabilities_accepts_a_valid_matrix():
    validate_probabilities(torch.tensor([[0.25, 0.75]]), num_nodes=1, num_classes=2)


@pytest.mark.parametrize(
    "probs, num_nodes, num_classes, message",
    [
        (torch.tensor([[0.5, 0.5]]), 2, 2, "shape"),
        (torch.tensor([[float("nan"), 1.0]]), 1, 2, "NaN"),
        (torch.tensor([[1.5, -0.5]]), 1, 2, r"\[0, 1\]"),
        (torch.tensor([[0.2, 0.2]]), 1, 2, "sum to 1"),
    ],
)
def test_validate_probabilities_rejects_each_broken_guarantee(
    probs, num_nodes, num_classes, message
):
    with pytest.raises(ValueError, match=message):
        validate_probabilities(probs, num_nodes=num_nodes, num_classes=num_classes)


def test_predicted_labels_pick_the_most_probable_class():
    scores = NodeScores(probabilities=torch.tensor([[0.1, 0.9], [0.8, 0.2]]))
    assert scores.predicted_labels().tolist() == [1, 0]


def test_to_dict_is_json_serialisable_and_carries_the_version():
    import json

    scores = NodeScores(probabilities=torch.tensor([[0.5, 0.5]]))
    payload = json.loads(json.dumps(scores.to_dict()))
    assert payload == {
        "contract_version": 1,
        "num_nodes": 1,
        "num_classes": 2,
        "probabilities": [[0.5, 0.5]],
    }


# ---------------------------------------------------------------------------
# With the real v1 baseline model (needs torch_geometric, like the smoke test)
# ---------------------------------------------------------------------------


def test_gcn_scores_satisfy_the_contract_including_isolated_nodes():
    pytest.importorskip("torch_geometric")
    from astroml.models.gcn import GCN

    torch.manual_seed(0)
    model = GCN(input_dim=3, hidden_dim=8, output_dim=4)
    x = torch.randn(5, 3)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])  # nodes 3 and 4 are isolated

    scores = predict_node_scores(model, x, edges)

    assert scores.probabilities.shape == (5, 4)
    assert torch.allclose(scores.probabilities.sum(dim=1), torch.ones(5), atol=1e-4)
    assert bool(torch.isfinite(scores.probabilities).all())


def test_gcn_empty_graph_is_scored_like_a_graph_of_isolated_nodes():
    pytest.importorskip("torch_geometric")
    from astroml.models.gcn import GCN

    torch.manual_seed(0)
    model = GCN(input_dim=3, hidden_dim=8, output_dim=2)
    x = torch.randn(4, 3)

    scores = predict_node_scores(model, x, torch.zeros(2, 0, dtype=torch.long))

    assert scores.probabilities.shape == (4, 2)
