"""Validation of snapshot node and edge index mappings (#1159).

An ``edge_index`` addresses ``nodes`` by position. Inconsistent mappings must
be rejected at construction, not silently produce a graph that points at the
wrong embedding row.
"""

from __future__ import annotations

import pytest

from astroml.features.graph.batch_processor import (
    build_adjacency_matrix_sparse,
    validate_node_index,
)
from astroml.features.graph.edge_types import (
    EdgeTypeVocabulary,
    InvalidIndexMappingError,
    TypedEdgeIndex,
    build_typed_edge_index,
    validate_index_mapping,
)


def _vocab() -> EdgeTypeVocabulary:
    return EdgeTypeVocabulary(["native", "USDC"])


def _valid() -> TypedEdgeIndex:
    return TypedEdgeIndex(
        nodes=("A", "B"),
        edge_index=((0,), (1,)),
        edge_type=(0,),
        vocabulary=_vocab(),
    )


class TestTypedEdgeIndexValidation:
    def test_valid_mapping_is_accepted(self):
        index = _valid()
        assert index.nodes == ("A", "B")
        assert index.edge_index == ((0,), (1,))

    @pytest.mark.parametrize(
        "nodes, edge_index, edge_type",
        [
            (("A", "A"), ((0,), (1,)), (0,)),  # duplicate node id
            (("A", "B"), ((0,), (0, 1)), (0,)),  # row length mismatch
            (("A", "B"), ((2,), (0,)), (0,)),  # source out of range
            (("A", "B"), ((0,), (2,)), (0,)),  # destination out of range
            (("A", "B"), ((-1,), (0,)), (0,)),  # negative index
            (("A", "B"), ((True,), (0,)), (0,)),  # bool is not an index
            (("A", "B"), ((0,), (1,)), (0, 1)),  # edge_type length mismatch
            (("A", "B"), ((0,), (1,)), (5,)),  # relation out of vocabulary
        ],
    )
    def test_inconsistent_mapping_is_rejected(self, nodes, edge_index, edge_type):
        with pytest.raises(InvalidIndexMappingError):
            TypedEdgeIndex(
                nodes=nodes,
                edge_index=edge_index,
                edge_type=edge_type,
                vocabulary=_vocab(),
            )

    def test_edge_type_without_num_relations_is_rejected(self):
        with pytest.raises(InvalidIndexMappingError, match="num_relations"):
            validate_index_mapping(("A", "B"), ((0,), (1,)), edge_type=(0,))

    def test_empty_graph_is_valid(self):
        index = TypedEdgeIndex(
            nodes=(),
            edge_index=((), ()),
            edge_type=(),
            vocabulary=EdgeTypeVocabulary([]),
        )
        assert index.num_relations == 0

    def test_built_index_is_consistent(self):
        edges = [
            {"src": "B", "dst": "A", "asset": "native"},
            {"src": "A", "dst": "C", "asset": "USDC"},
        ]
        index = build_typed_edge_index(edges)

        assert index.nodes == ("A", "B", "C")
        validate_index_mapping(
            index.nodes,
            index.edge_index,
            edge_type=index.edge_type,
            num_relations=index.num_relations,
        )


class TestAdjacencyNodeIndexValidation:
    def test_valid_node_index_passes(self):
        validate_node_index({"A": 0, "B": 1})

    def test_empty_node_index_passes(self):
        validate_node_index({})

    @pytest.mark.parametrize(
        "node_index",
        [
            {"A": 0, "B": 0},  # duplicate
            {"A": 1},  # does not start at 0
            {"A": 0, "B": 2},  # gap
            {"A": -1},  # negative
        ],
    )
    def test_invalid_node_index_is_rejected(self, node_index):
        with pytest.raises(InvalidIndexMappingError):
            validate_node_index(node_index)

    def test_edge_outside_node_index_raises_by_default(self):
        edges = [{"src": "A", "dst": "Z", "amount": 1.0}]
        with pytest.raises(InvalidIndexMappingError, match="not in node_index"):
            build_adjacency_matrix_sparse(edges, node_index={"A": 0})

    def test_non_strict_mode_keeps_filtering_behaviour(self):
        edges = [{"src": "A", "dst": "Z", "amount": 1.0}]
        matrix, node_index = build_adjacency_matrix_sparse(
            edges, node_index={"A": 0}, strict=False
        )
        assert node_index == {"A": 0}
        assert matrix.shape == (1, 1)
        assert matrix.nnz == 0

    def test_valid_node_index_builds_the_matrix(self):
        edges = [{"src": "A", "dst": "B", "amount": 2.0}]
        matrix, node_index = build_adjacency_matrix_sparse(
            edges, node_index={"A": 0, "B": 1}
        )
        assert node_index == {"A": 0, "B": 1}
        assert matrix.shape == (2, 2)
        assert matrix[0, 1] == 2.0
