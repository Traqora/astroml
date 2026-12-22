"""Tests for astroml.tasks.llm_jobs.embedding_job (Issue #1399)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from astroml.tasks.llm_jobs.embedding_job import EmbeddingJobHandler


class TestEmbeddingJobHandler:
    """Tests for EmbeddingJobHandler.process_item."""

    def test_type_and_description(self) -> None:
        handler = EmbeddingJobHandler()
        assert handler.type == "embedding"
        assert "embeddings" in handler.description.lower()

    @pytest.mark.asyncio
    async def test_embeds_item_text(self) -> None:
        handler = EmbeddingJobHandler()
        provider = MagicMock()
        provider.embed.return_value = [0.1, 0.2, 0.3]

        result = await handler.process_item({"text": "hello world"}, provider)

        provider.embed.assert_called_once_with("hello world")
        assert result == {"embedding": [0.1, 0.2, 0.3], "dimensions": 3}

    @pytest.mark.asyncio
    async def test_falls_back_to_id_when_text_missing(self) -> None:
        handler = EmbeddingJobHandler()
        provider = MagicMock()
        provider.embed.return_value = [0.5]

        await handler.process_item({"id": 42}, provider)

        provider.embed.assert_called_once_with("42")

    @pytest.mark.asyncio
    async def test_falls_back_to_id_when_text_is_empty_string(self) -> None:
        handler = EmbeddingJobHandler()
        provider = MagicMock()
        provider.embed.return_value = [0.5]

        await handler.process_item({"text": "", "id": "item-7"}, provider)

        provider.embed.assert_called_once_with("item-7")

    @pytest.mark.asyncio
    async def test_missing_text_and_id_embeds_empty_string(self) -> None:
        handler = EmbeddingJobHandler()
        provider = MagicMock()
        provider.embed.return_value = []

        result = await handler.process_item({}, provider)

        provider.embed.assert_called_once_with("")
        assert result["dimensions"] == 0

    @pytest.mark.asyncio
    async def test_dimensions_matches_vector_length(self) -> None:
        handler = EmbeddingJobHandler()
        provider = MagicMock()
        provider.embed.return_value = [0.1] * 1536

        result = await handler.process_item({"text": "long vector"}, provider)

        assert result["dimensions"] == 1536
