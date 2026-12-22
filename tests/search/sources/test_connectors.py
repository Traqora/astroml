"""Focused tests for astroml.search.sources.connectors."""

from __future__ import annotations

import os

import pytest

from astroml.search.sources.connectors import (
    AlertsConnector,
    BaseSourceConnector,
    CodeConnector,
    DocsConnector,
    ModelsConnector,
    TransactionsConnector,
)


class TestBaseSourceConnector:
    def test_init_sets_name(self):
        connector = BaseSourceConnector("example")
        assert connector.name == "example"

    def test_fetch_documents_not_implemented(self):
        connector = BaseSourceConnector("example")
        with pytest.raises(NotImplementedError):
            connector.fetch_documents()


class TestDocsConnector:
    def test_name_is_documentation(self):
        connector = DocsConnector()
        assert connector.name == "documentation"

    def test_default_docs_dir(self):
        connector = DocsConnector()
        assert connector.docs_dir == "docs"

    def test_fetch_documents_reads_markdown_files(self, tmp_path):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        md_file = docs_dir / "guide.md"
        md_file.write_text("# Guide\nSome content.", encoding="utf-8")

        connector = DocsConnector(docs_dir=str(docs_dir))
        docs = connector.fetch_documents()

        assert len(docs) == 1
        assert docs[0]["id"] == "doc_guide.md"
        assert docs[0]["title"] == "guide.md"
        assert docs[0]["content"] == "# Guide\nSome content."
        assert docs[0]["type"] == "documentation"
        assert docs[0]["path"] == str(md_file)

    def test_fetch_documents_finds_nested_markdown_files(self, tmp_path):
        docs_dir = tmp_path / "docs"
        nested = docs_dir / "nested"
        nested.mkdir(parents=True)
        (nested / "deep.md").write_text("deep content", encoding="utf-8")

        connector = DocsConnector(docs_dir=str(docs_dir))
        docs = connector.fetch_documents()

        assert len(docs) == 1
        assert docs[0]["id"] == "doc_deep.md"

    def test_fetch_documents_returns_fallback_when_dir_missing(self, tmp_path):
        missing_dir = tmp_path / "does_not_exist"

        connector = DocsConnector(docs_dir=str(missing_dir))
        docs = connector.fetch_documents()

        assert len(docs) == 1
        assert docs[0]["id"] == "doc_intro"
        assert docs[0]["type"] == "documentation"

    def test_fetch_documents_returns_fallback_when_dir_empty(self, tmp_path):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()

        connector = DocsConnector(docs_dir=str(docs_dir))
        docs = connector.fetch_documents()

        assert len(docs) == 1
        assert docs[0]["id"] == "doc_intro"

    def test_fetch_documents_skips_unreadable_file(self, tmp_path, monkeypatch):
        from astroml.utils.exceptions import AstroMLError

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "broken.md").write_text("content", encoding="utf-8")

        def raise_astroml_error(*args, **kwargs):
            raise AstroMLError("cannot read file")

        monkeypatch.setattr("builtins.open", raise_astroml_error)

        connector = DocsConnector(docs_dir=str(docs_dir))
        docs = connector.fetch_documents()

        # No files were readable, so the fallback doc is returned.
        assert len(docs) == 1
        assert docs[0]["id"] == "doc_intro"


class TestTransactionsConnector:
    def test_name_is_transactions(self):
        connector = TransactionsConnector()
        assert connector.name == "transactions"

    def test_fetch_documents_returns_two_mock_transactions(self):
        connector = TransactionsConnector()
        docs = connector.fetch_documents()

        assert len(docs) == 2
        assert all(doc["type"] == "transaction" for doc in docs)
        assert docs[0]["id"] == "tx_1001"
        assert docs[0]["metadata"]["amount"] == 50000.0
        assert docs[1]["id"] == "tx_1002"


class TestAlertsConnector:
    def test_name_is_alerts(self):
        connector = AlertsConnector()
        assert connector.name == "alerts"

    def test_fetch_documents_returns_two_mock_alerts(self):
        connector = AlertsConnector()
        docs = connector.fetch_documents()

        assert len(docs) == 2
        assert all(doc["type"] == "alert" for doc in docs)
        assert docs[0]["metadata"]["severity"] == "critical"
        assert docs[1]["metadata"]["severity"] == "warning"


class TestModelsConnector:
    def test_name_is_models(self):
        connector = ModelsConnector()
        assert connector.name == "models"

    def test_fetch_documents_returns_one_mock_model(self):
        connector = ModelsConnector()
        docs = connector.fetch_documents()

        assert len(docs) == 1
        assert docs[0]["type"] == "model"
        assert docs[0]["metadata"]["framework"] == "xgboost"


class TestCodeConnector:
    def test_name_is_code(self):
        connector = CodeConnector()
        assert connector.name == "code"

    def test_fetch_documents_returns_one_mock_code_sample(self):
        connector = CodeConnector()
        docs = connector.fetch_documents()

        assert len(docs) == 1
        assert docs[0]["type"] == "code"
        assert docs[0]["metadata"]["language"] == "python"
