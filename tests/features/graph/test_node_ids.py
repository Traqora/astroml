"""Stable account node identifiers (#1156).

Node identity is a pure function of the address: canonicalised once and
independent of row order, window or process. The integer index is
deterministic for a given node set.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from astroml.features.graph.node_ids import (
    NodeIndex,
    account_node_id,
    account_node_ids,
)
from astroml.features.graph.snapshot import Edge, SnapshotWindow

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2024, 1, 2, tzinfo=timezone.utc)


class TestAccountNodeId:
    def test_address_is_the_identifier(self):
        assert account_node_id("GABCDEF") == "GABCDEF"

    def test_surrounding_whitespace_is_canonicalised(self):
        assert account_node_id("  GABCDEF\n") == "GABCDEF"

    def test_case_is_preserved(self):
        """StrKey is case-sensitive; folding would merge distinct accounts."""
        assert account_node_id("Gabc") != account_node_id("GABC")

    @pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
    def test_empty_addresses_are_rejected(self, bad):
        with pytest.raises(ValueError, match="empty"):
            account_node_id(bad)

    @pytest.mark.parametrize("bad", ["GA BB", "GA\tBB", "GA\x00BB"])
    def test_embedded_whitespace_or_nul_is_rejected(self, bad):
        with pytest.raises(ValueError, match="whitespace or NUL"):
            account_node_id(bad)

    def test_non_string_is_rejected(self):
        with pytest.raises(TypeError):
            account_node_id(123)  # type: ignore[arg-type]

    def test_ids_do_not_depend_on_input_order(self):
        addresses = ["GCCC", "GAAA", "GBBB", "GAAA"]
        assert account_node_ids(addresses) == ("GAAA", "GBBB", "GCCC")
        assert account_node_ids(reversed(addresses)) == ("GAAA", "GBBB", "GCCC")


class TestNodeIndex:
    def test_indices_are_sorted_and_contiguous(self):
        index = NodeIndex.from_addresses(["GCCC", "GAAA", "GBBB"])

        assert index.nodes == ("GAAA", "GBBB", "GCCC")
        assert [index.index_of(a) for a in ("GAAA", "GBBB", "GCCC")] == [0, 1, 2]
        assert index.as_dict() == {"GAAA": 0, "GBBB": 1, "GCCC": 2}

    def test_same_address_set_in_any_order_gives_the_same_mapping(self):
        first = NodeIndex.from_addresses(["GB", "GA"])
        second = NodeIndex.from_addresses(["GA", "GB"])

        assert first == second
        assert first.as_dict() == second.as_dict()

    def test_duplicate_addresses_collapse(self):
        assert NodeIndex.from_addresses(["GA", "GA", "GB"]).nodes == ("GA", "GB")

    def test_unknown_address_raises(self):
        index = NodeIndex.from_addresses(["GA"])
        with pytest.raises(KeyError):
            index.index_of("GB")

    def test_node_at_roundtrips(self):
        index = NodeIndex.from_addresses(["GB", "GA"])
        for position in range(len(index)):
            assert index.index_of(index.node_at(position)) == position

    def test_out_of_range_index_raises(self):
        with pytest.raises(IndexError):
            NodeIndex.from_addresses(["GA"]).node_at(1)

    def test_unsorted_or_duplicated_nodes_are_rejected(self):
        with pytest.raises(ValueError, match="unique and sorted"):
            NodeIndex(("GB", "GA"))
        with pytest.raises(ValueError, match="unique and sorted"):
            NodeIndex(("GA", "GA"))

    def test_empty_graph_has_empty_index(self):
        index = NodeIndex.from_addresses([])
        assert len(index) == 0
        assert index.as_dict() == {}


class TestSnapshotWindowUsesStableIds:
    def _window(self, nodes):
        edges = [Edge(src=src, dst=dst, timestamp=ts) for src, dst, ts in nodes]
        return SnapshotWindow(index=0, start=T0, end=T1, edges=edges, nodes={n for e in edges for n in (e.src, e.dst)})

    def test_stable_node_ids_are_sorted(self):
        window = self._window([("GCCC", "GAAA", 2), ("GBBB", "GAAA", 1)])
        assert window.stable_node_ids() == ("GAAA", "GBBB", "GCCC")

    def test_node_index_matches_the_stable_ids(self):
        window = self._window([("GCCC", "GAAA", 2), ("GBBB", "GAAA", 1)])
        index = window.node_index()
        assert list(index) == list(window.stable_node_ids())
        assert sorted(index.values()) == [0, 1, 2]
