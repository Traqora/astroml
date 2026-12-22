"""Tests for self-supervised link prediction task and model."""

from __future__ import annotations

import json
import random

import pytest
import torch

from astroml.features.graph.snapshot import Edge
from astroml.tasks.link_prediction_task import (
    LedgerSplit,
    LinkPredictionTask,
    assert_no_future_leakage,
    sample_negative_edges,
)
from astroml.validation.leakage import LeakageError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_edges(n: int = 20, max_ledger: int = 10) -> list[Edge]:
    """Return n edges with ledger timestamps spread across max_ledger values."""
    rng = random.Random(42)
    accounts = [f"account_{i}" for i in range(6)]
    edges = []
    for i in range(n):
        src = rng.choice(accounts)
        dst = rng.choice([a for a in accounts if a != src])
        ts = rng.randint(1, max_ledger)
        edges.append(Edge(src=src, dst=dst, timestamp=ts))
    return edges


# ---------------------------------------------------------------------------
# LedgerSplit
# ---------------------------------------------------------------------------


class TestLedgerSplit:
    def test_num_nodes(self):
        edges = _make_edges(10)
        accounts = {e.src for e in edges} | {e.dst for e in edges}
        node_index = {a: i for i, a in enumerate(sorted(accounts))}
        split = LedgerSplit(context_edges=edges, future_edges=[], node_index=node_index)
        assert split.num_nodes == len(accounts)

    def test_to_edge_index_shape(self):
        edges = [Edge("a", "b", 1), Edge("b", "c", 2)]
        node_index = {"a": 0, "b": 1, "c": 2}
        split = LedgerSplit(context_edges=edges, future_edges=[], node_index=node_index)
        ei = split.to_edge_index(edges)
        assert ei.shape == (2, 2)
        assert ei.dtype == torch.long

    def test_to_edge_index_unknown_accounts_skipped(self):
        edges = [Edge("a", "b", 1), Edge("x", "y", 2)]  # x, y not in index
        node_index = {"a": 0, "b": 1}
        split = LedgerSplit(context_edges=edges, future_edges=[], node_index=node_index)
        ei = split.to_edge_index(edges)
        assert ei.shape == (2, 1)  # only the a→b edge

    def test_to_edge_index_empty(self):
        node_index = {"a": 0, "b": 1}
        split = LedgerSplit(context_edges=[], future_edges=[], node_index=node_index)
        ei = split.to_edge_index([])
        assert ei.shape == (2, 0)


# ---------------------------------------------------------------------------
# sample_negative_edges
# ---------------------------------------------------------------------------


class TestSampleNegativeEdges:
    def test_no_positives_in_negatives(self):
        pos_set = {(0, 1), (1, 2)}
        negs = sample_negative_edges(
            num_nodes=5, positive_set=pos_set, num_samples=10, rng=random.Random(0)
        )
        for u, v in negs:
            assert (u, v) not in pos_set

    def test_no_self_loops(self):
        negs = sample_negative_edges(
            num_nodes=10, positive_set=set(), num_samples=20, rng=random.Random(0)
        )
        for u, v in negs:
            assert u != v

    def test_returns_at_most_num_samples(self):
        negs = sample_negative_edges(
            num_nodes=4, positive_set=set(), num_samples=100, rng=random.Random(0)
        )
        # 4 nodes → at most 4*3=12 directed non-self-loop pairs
        assert len(negs) <= 12

    def test_uniqueness(self):
        negs = sample_negative_edges(
            num_nodes=20, positive_set=set(), num_samples=30, rng=random.Random(1)
        )
        assert len(negs) == len(set(negs))

    def test_empty_and_saturated_graphs_return_no_negatives(self):
        assert sample_negative_edges(0, set(), 10, rng=random.Random(0)) == []
        saturated_pairs = {(u, v) for u in range(3) for v in range(3) if u != v}
        assert sample_negative_edges(3, saturated_pairs, 10, rng=random.Random(0)) == []

    def test_dense_graph_returns_only_feasible_negative_pairs(self):
        positives = {(0, 1), (1, 0), (0, 2), (2, 0), (1, 2)}
        negatives = sample_negative_edges(
            num_nodes=3,
            positive_set=positives,
            num_samples=10,
            max_attempts=100,
            rng=random.Random(3),
        )
        assert negatives == [(2, 1)]

    def test_invalid_sampling_bounds_raise(self):
        with pytest.raises(ValueError, match="num_nodes"):
            sample_negative_edges(-1, set(), 1)
        with pytest.raises(ValueError, match="num_samples"):
            sample_negative_edges(2, set(), -1)


class TestSyntheticLedgerDataset:
    def test_generation_is_reproducible_and_metadata_persists(self, tmp_path):
        from astroml.training.synthetic_dataset import generate_synthetic_ledger_dataset

        dataset = generate_synthetic_ledger_dataset(
            num_accounts=5, num_edges=15, num_ledgers=8, feature_dim=4, seed=10
        )
        repeated = generate_synthetic_ledger_dataset(
            num_accounts=5, num_edges=15, num_ledgers=8, feature_dim=4, seed=10
        )

        assert dataset.edges == repeated.edges
        assert torch.equal(dataset.node_features, repeated.node_features)
        assert dataset.features_for({"account_1": 0, "account_0": 1}).shape == (2, 4)

        metadata_path = dataset.save_metadata(tmp_path / "metadata" / "dataset.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["node_count"] == 5
        assert metadata["edge_count"] == 15
        assert metadata["first_timestamp"] == min(edge.timestamp for edge in dataset.edges)
        assert metadata["last_timestamp"] == max(edge.timestamp for edge in dataset.edges)
        assert metadata["seed"] == 10
        assert dataset.lineage.start.timestamp() == 1
        assert dataset.lineage.end.timestamp() == 8

    def test_empty_dataset_has_empty_bounds_and_rejects_impossible_edges(self):
        from astroml.training.synthetic_dataset import generate_synthetic_ledger_dataset

        dataset = generate_synthetic_ledger_dataset(
            num_accounts=0, num_edges=0, num_ledgers=1, feature_dim=4
        )
        assert dataset.node_features.shape == (0, 4)
        assert dataset.lineage.first_timestamp is None
        assert dataset.lineage.last_timestamp is None

        with pytest.raises(ValueError, match="at least two accounts"):
            generate_synthetic_ledger_dataset(num_accounts=1, num_edges=1)


class _FixedScoreModel:
    def eval(self):
        return self

    def encode(self, node_features, edge_index):
        return node_features.new_zeros((node_features.shape[0], 1))

    def decode(self, embeddings, edge_index):
        return embeddings.new_zeros((edge_index.shape[1],))


class TestLinkPredictionEvaluationBoundaries:
    def test_empty_evaluation_returns_defined_metrics(self):
        task = LinkPredictionTask([], n_future=1)
        split = LedgerSplit(context_edges=[], future_edges=[], node_index={})

        assert task.evaluate(_FixedScoreModel(), split, torch.empty((0, 1))) == {
            "auc": 0.5,
            "avg_precision": 0.0,
        }

    def test_single_class_evaluation_returns_defined_metrics(self):
        task = LinkPredictionTask([], n_future=1)
        positive_edges = [Edge("a", "b", 1), Edge("b", "a", 1)]
        split = LedgerSplit(
            context_edges=[],
            future_edges=positive_edges,
            node_index={"a": 0, "b": 1},
        )

        assert task.evaluate(_FixedScoreModel(), split, torch.zeros((2, 1))) == {
            "auc": 0.5,
            "avg_precision": 1.0,
        }

    def test_two_class_evaluation_returns_ranked_metrics(self):
        task = LinkPredictionTask([], n_future=1, seed=0)
        split = LedgerSplit(
            context_edges=[],
            future_edges=[Edge("a", "b", 1)],
            node_index={"a": 0, "b": 1, "c": 2},
        )

        assert task.evaluate(_FixedScoreModel(), split, torch.zeros((3, 1))) == {
            "auc": 0.5,
            "avg_precision": 0.5,
        }


# ---------------------------------------------------------------------------
# LinkPredictionTask.build_splits
# ---------------------------------------------------------------------------


class TestBuildSplits:
    def test_splits_are_produced(self):
        edges = _make_edges(30, max_ledger=15)
        task = LinkPredictionTask(edges, n_future=3, seed=0)
        splits = task.build_splits()
        assert len(splits) > 0

    def test_context_strictly_before_future(self):
        edges = _make_edges(30, max_ledger=15)
        task = LinkPredictionTask(edges, n_future=3, seed=0)
        for split in task.build_splits():
            ctx_max = max(e.timestamp for e in split.context_edges)
            fut_min = min(e.timestamp for e in split.future_edges)
            assert ctx_max < fut_min, f"Context max={ctx_max} is not < future min={fut_min}"

    def test_future_window_bounded_by_n_future(self):
        edges = _make_edges(40, max_ledger=20)
        n_future = 4
        task = LinkPredictionTask(edges, n_future=n_future, seed=0)
        for split in task.build_splits():
            fut_min = min(e.timestamp for e in split.future_edges)
            fut_max = max(e.timestamp for e in split.future_edges)
            assert fut_max < fut_min + n_future

    def test_context_ledgers_restricts_window(self):
        edges = _make_edges(50, max_ledger=20)
        task = LinkPredictionTask(edges, n_future=3, context_ledgers=2, seed=0)
        for split in task.build_splits():
            ctx_ledgers = {e.timestamp for e in split.context_edges}
            assert len(ctx_ledgers) <= 2

    def test_empty_edges_returns_no_splits(self):
        task = LinkPredictionTask([], n_future=5, seed=0)
        assert task.build_splits() == []

    def test_node_index_covers_all_accounts(self):
        edges = _make_edges(20, max_ledger=10)
        task = LinkPredictionTask(edges, n_future=3, seed=0)
        for split in task.build_splits():
            all_accounts = (
                {e.src for e in split.context_edges}
                | {e.dst for e in split.context_edges}
                | {e.src for e in split.future_edges}
                | {e.dst for e in split.future_edges}
            )
            assert all_accounts <= set(split.node_index.keys())

    def test_invalid_n_future_raises(self):
        with pytest.raises(ValueError, match="n_future"):
            LinkPredictionTask(_make_edges(), n_future=0)

    def test_invalid_neg_ratio_raises(self):
        with pytest.raises(ValueError, match="neg_sampling_ratio"):
            LinkPredictionTask(_make_edges(), neg_sampling_ratio=0.0)


# ---------------------------------------------------------------------------
# LinkPredictionTask.sample_negatives
# ---------------------------------------------------------------------------


class TestSampleNegatives:
    def _make_split(self) -> LedgerSplit:
        edges = [Edge("a", "b", 1), Edge("b", "c", 1)]
        future = [Edge("a", "c", 2)]
        node_index = {"a": 0, "b": 1, "c": 2}
        return LedgerSplit(context_edges=edges, future_edges=future, node_index=node_index)

    def test_returns_tensor_shape(self):
        task = LinkPredictionTask(_make_edges(), n_future=3, seed=0)
        split = self._make_split()
        neg = task.sample_negatives(split)
        assert neg.dim() == 2
        assert neg.shape[0] == 2

    def test_negatives_not_in_future_edges(self):
        task = LinkPredictionTask(_make_edges(), n_future=3, seed=42)
        split = self._make_split()
        neg = task.sample_negatives(split)
        future_pairs = {(0, 2)}  # a→c in node_index
        for i in range(neg.size(1)):
            assert (neg[0, i].item(), neg[1, i].item()) not in future_pairs


class TestLinkPredictionTrainingContract:
    def test_train_step_rejects_features_with_wrong_model_width(self):
        edges = [Edge("a", "b", 1), Edge("b", "c", 1), Edge("a", "c", 2)]
        split = LedgerSplit(
            context_edges=edges[:2],
            future_edges=edges[2:],
            node_index={"a": 0, "b": 1, "c": 2},
        )
        task = LinkPredictionTask(edges, n_future=1)
        model = torch.nn.Linear(4, 1)
        model.input_dim = 4
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        with pytest.raises(ValueError, match="model input_dim=4"):
            task.train_step(model, optimizer, split, torch.randn(3, 3))


# ---------------------------------------------------------------------------
# LinkPredictor model (unit tests — no GCN forward, just decoder logic)
# ---------------------------------------------------------------------------


class TestLinkPredictorDecoder:
    """Test encoder, decoder, and loss contracts."""

    def _dummy_embeddings(self, n=8, dim=16) -> torch.Tensor:
        torch.manual_seed(0)
        return torch.randn(n, dim)

    def test_dot_decoder_shape(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=16, decoder="dot")
        z = self._dummy_embeddings()
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        scores = model.decode(z, edge_index)
        assert scores.shape == (3,)

    def test_encode_and_forward_shapes(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=12)
        x = torch.randn(4, 8)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        query_edge_index = torch.tensor([[0, 2, 1], [2, 3, 0]], dtype=torch.long)

        embeddings = model.encode(x, edge_index)
        scores = model(x, edge_index, query_edge_index)

        assert embeddings.shape == (4, 12)
        assert scores.shape == (3,)

    def test_encode_rejects_mismatched_feature_width(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=12)
        with pytest.raises(ValueError, match="input_dim=8"):
            model.encode(torch.randn(4, 7), torch.zeros((2, 0), dtype=torch.long))

    def test_decode_rejects_noncanonical_edge_shape(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=12)
        with pytest.raises(ValueError, match=r"shape \[2, E\]"):
            model.decode(torch.randn(4, 12), torch.zeros((0, 2), dtype=torch.long))

    def test_model_rejects_nonpositive_dimensions(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        with pytest.raises(ValueError, match="positive integers"):
            LinkPredictor(input_dim=0, hidden_dims=[16], embedding_dim=12)


class TestTemporalTrainingPartition:
    def test_final_temporal_split_is_held_out(self):
        pytest.importorskip("torch_geometric")
        from astroml.training.train_link_prediction import _partition_train_eval_splits

        train_split = LedgerSplit([], [Edge("a", "b", 1)], {"a": 0, "b": 1})
        overlapping_split = LedgerSplit(
            [], [Edge("a", "b", 3), Edge("b", "a", 4)], {"a": 0, "b": 1}
        )
        eval_split = LedgerSplit([], [Edge("a", "b", 4)], {"a": 0, "b": 1})
        splits = [train_split, overlapping_split, eval_split]
        training_splits, eval_split = _partition_train_eval_splits(splits)

        assert training_splits == [train_split]
        assert eval_split is splits[-1]

    def test_partition_requires_a_training_and_eval_split(self):
        pytest.importorskip("torch_geometric")
        from astroml.training.train_link_prediction import _partition_train_eval_splits

        with pytest.raises(RuntimeError, match="At least two temporal splits"):
            _partition_train_eval_splits([object()])

    def test_partition_rejects_only_overlapping_training_windows(self):
        pytest.importorskip("torch_geometric")
        from astroml.training.train_link_prediction import _partition_train_eval_splits

        split = LedgerSplit([], [Edge("a", "b", 4)], {"a": 0, "b": 1})
        with pytest.raises(RuntimeError, match="No training split ends"):
            _partition_train_eval_splits([split, split])

    def test_mlp_decoder_shape(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=16, decoder="mlp")
        z = self._dummy_embeddings()
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        scores = model.decode(z, edge_index)
        assert scores.shape == (2,)

    def test_loss_is_scalar(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=16)
        z = self._dummy_embeddings()
        pos = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        neg = torch.tensor([[0, 2], [3, 4]], dtype=torch.long)
        loss = model.loss(z, pos, neg)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_loss_decreases_with_training(self):
        try:
            from astroml.models.link_prediction import LinkPredictor
        except ImportError:
            pytest.skip("torch_geometric not installed")

        torch.manual_seed(1)
        model = LinkPredictor(input_dim=8, hidden_dims=[16], embedding_dim=16)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Fixed embeddings simulating encoder output
        z = self._dummy_embeddings()
        pos = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        neg = torch.tensor([[4, 5, 6], [5, 6, 7]], dtype=torch.long)

        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            loss = model.loss(z, pos, neg)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "Loss should decrease over training steps"


# ---------------------------------------------------------------------------
# Future-leakage guard (#1187)
# ---------------------------------------------------------------------------


class TestFutureLeakageGuard:
    """Future edges must never enter the training context, nor context edges the labels."""

    def test_built_splits_record_their_boundary_and_respect_it(self):
        edges = [
            Edge(src="a", dst="b", timestamp=1),
            Edge(src="b", dst="c", timestamp=2),
            Edge(src="a", dst="c", timestamp=3),
            Edge(src="c", dst="a", timestamp=4),
        ]
        splits = LinkPredictionTask(edges, n_future=2).build_splits()
        assert splits
        for split in splits:
            assert split.boundary is not None
            assert all(e.timestamp < split.boundary for e in split.context_edges)
            assert all(
                split.boundary <= e.timestamp < split.boundary + 2 for e in split.future_edges
            )

    def test_context_edge_at_boundary_is_rejected(self):
        split = LedgerSplit(
            context_edges=[Edge(src="a", dst="b", timestamp=5)],
            future_edges=[Edge(src="b", dst="c", timestamp=5)],
            node_index={"a": 0, "b": 1, "c": 2},
            boundary=5,
        )
        with pytest.raises(LeakageError, match="context edge"):
            assert_no_future_leakage(split)

    def test_future_edge_before_boundary_is_rejected(self):
        split = LedgerSplit(
            context_edges=[Edge(src="a", dst="b", timestamp=1)],
            future_edges=[Edge(src="b", dst="c", timestamp=4)],
            node_index={"a": 0, "b": 1, "c": 2},
            boundary=5,
        )
        with pytest.raises(LeakageError, match="future edge"):
            assert_no_future_leakage(split)

    def test_split_without_boundary_is_not_checked(self):
        split = LedgerSplit(
            context_edges=[Edge(src="a", dst="b", timestamp=9)],
            future_edges=[Edge(src="b", dst="c", timestamp=1)],
            node_index={"a": 0, "b": 1, "c": 2},
        )
        assert_no_future_leakage(split)

    def test_train_step_refuses_a_leaked_split_before_touching_the_model(self):
        leaked = LedgerSplit(
            context_edges=[Edge(src="a", dst="b", timestamp=5)],
            future_edges=[Edge(src="b", dst="c", timestamp=5)],
            node_index={"a": 0, "b": 1, "c": 2},
            boundary=5,
        )
        task = LinkPredictionTask([], n_future=1)
        # Model, optimizer and features are None: the guard must fail first.
        with pytest.raises(LeakageError):
            task.train_step(None, None, leaked, None)  # type: ignore[arg-type]
# Seeded negative sampling (#1188)
# ---------------------------------------------------------------------------


class TestSeededNegativeSampling:
    """Same seed, same negatives, regardless of how many splits were sampled first."""

    def _splits(self, seed: int | None):
        task = LinkPredictionTask(_make_edges(60, max_ledger=12), n_future=2, seed=seed)
        return task, task.build_splits()

    def test_same_seed_gives_same_negatives_across_instances(self):
        task_a, splits_a = self._splits(seed=7)
        task_b, splits_b = self._splits(seed=7)
        assert len(splits_a) >= 2
        for sa, sb in zip(splits_a, splits_b):
            assert torch.equal(task_a.sample_negatives(sa), task_b.sample_negatives(sb))

    def test_negatives_for_a_split_do_not_depend_on_call_order(self):
        task_fwd, splits = self._splits(seed=11)
        forward = [task_fwd.sample_negatives(s) for s in splits]

        task_rev, splits_rev = self._splits(seed=11)
        reverse = [task_rev.sample_negatives(s) for s in reversed(splits_rev)]
        reverse.reverse()

        for a, b in zip(forward, reverse):
            assert torch.equal(a, b)

    def test_repeated_calls_on_the_same_split_are_identical(self):
        task, splits = self._splits(seed=3)
        first = task.sample_negatives(splits[0])
        second = task.sample_negatives(splits[0])
        assert torch.equal(first, second)

    def test_different_seeds_give_different_negatives(self):
        task_a, splits_a = self._splits(seed=1)
        task_b, splits_b = self._splits(seed=2)
        differs = any(
            not torch.equal(task_a.sample_negatives(sa), task_b.sample_negatives(sb))
            for sa, sb in zip(splits_a, splits_b)
        )
        assert differs

    def test_unseeded_task_still_produces_valid_negatives(self):
        task, splits = self._splits(seed=None)
        neg = task.sample_negatives(splits[0])
        assert neg.dim() == 2 and neg.size(0) == 2
