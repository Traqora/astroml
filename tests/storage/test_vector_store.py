"""Tests for MockVectorStore collection management and search behavior (Issue #1398)."""

from __future__ import annotations

import pytest

from astroml.storage.vector_store import MockVectorStore


class TestCreateCollection:
    def test_creates_a_new_collection_with_given_dimension(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=128)
        assert store.collections["docs"] == {"dimension": 128, "data": []}

    def test_is_idempotent_and_does_not_wipe_existing_data(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=128)
        store.add_documents("docs", [{"id": 1}])
        store.create_collection("docs", dimension=128)
        assert store.collections["docs"]["data"] == [{"id": 1}]


class TestAddDocuments:
    def test_appends_documents_to_an_existing_collection(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=4)
        store.add_documents("docs", [{"id": 1}, {"id": 2}])
        assert store.collections["docs"]["data"] == [{"id": 1}, {"id": 2}]

    def test_accumulates_across_multiple_calls(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=4)
        store.add_documents("docs", [{"id": 1}])
        store.add_documents("docs", [{"id": 2}])
        assert store.collections["docs"]["data"] == [{"id": 1}, {"id": 2}]

    def test_raises_for_unknown_collection(self):
        store = MockVectorStore()
        with pytest.raises(ValueError, match="missing does not exist"):
            store.add_documents("missing", [{"id": 1}])


class TestSearch:
    def test_returns_up_to_top_k_documents(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=4)
        store.add_documents("docs", [{"id": i} for i in range(5)])
        results = store.search("docs", query_vector=[0.0, 0.0, 0.0, 0.0], top_k=3)
        assert results == [{"id": 0}, {"id": 1}, {"id": 2}]

    def test_defaults_top_k_to_ten(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=4)
        store.add_documents("docs", [{"id": i} for i in range(15)])
        results = store.search("docs", query_vector=[0.0, 0.0, 0.0, 0.0])
        assert len(results) == 10

    def test_returns_empty_list_for_empty_collection(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=4)
        assert store.search("docs", query_vector=[0.0], top_k=5) == []

    def test_raises_for_unknown_collection(self):
        store = MockVectorStore()
        with pytest.raises(ValueError, match="missing does not exist"):
            store.search("missing", query_vector=[0.0], top_k=5)


class TestHybridSearch:
    def test_returns_up_to_top_k_documents(self):
        store = MockVectorStore()
        store.create_collection("docs", dimension=4)
        store.add_documents("docs", [{"id": i} for i in range(5)])
        results = store.hybrid_search(
            "docs", query_vector=[0.0, 0.0, 0.0, 0.0], text_query="stars", top_k=2
        )
        assert results == [{"id": 0}, {"id": 1}]

    def test_raises_for_unknown_collection(self):
        store = MockVectorStore()
        with pytest.raises(ValueError, match="missing does not exist"):
            store.hybrid_search("missing", query_vector=[0.0], text_query="stars", top_k=5)
