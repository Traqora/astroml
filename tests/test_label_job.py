"""Tests for astroml.tasks.llm_jobs.label_job (Issue #1401)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from astroml.tasks.llm_jobs.label_job import LABEL_PROMPT, LabelJobHandler


class TestLabelJobHandler:
    """Tests for LabelJobHandler.process_item."""

    def test_type_and_description(self) -> None:
        handler = LabelJobHandler()
        assert handler.type == "label"
        assert "label" in handler.description.lower()

    @pytest.mark.asyncio
    async def test_returns_lowercased_stripped_label(self) -> None:
        handler = LabelJobHandler()
        provider = MagicMock()
        provider.generate.return_value = "  Payment  \n"

        result = await handler.process_item(
            {"description": "coffee purchase", "amount": "4.50"}, provider
        )

        assert result == {"label": "payment"}

    @pytest.mark.asyncio
    async def test_formats_prompt_with_description_and_amount(self) -> None:
        handler = LabelJobHandler()
        provider = MagicMock()
        provider.generate.return_value = "transfer"

        await handler.process_item({"description": "wire transfer", "amount": "100"}, provider)

        expected_prompt = LABEL_PROMPT.format(description="wire transfer", amount="100")
        provider.generate.assert_called_once_with(expected_prompt, max_tokens=20)

    @pytest.mark.asyncio
    async def test_missing_description_defaults_to_empty(self) -> None:
        handler = LabelJobHandler()
        provider = MagicMock()
        provider.generate.return_value = "other"

        await handler.process_item({"amount": "10"}, provider)

        expected_prompt = LABEL_PROMPT.format(description="", amount="10")
        provider.generate.assert_called_once_with(expected_prompt, max_tokens=20)

    @pytest.mark.asyncio
    async def test_missing_amount_defaults_to_zero_string(self) -> None:
        handler = LabelJobHandler()
        provider = MagicMock()
        provider.generate.return_value = "exchange"

        await handler.process_item({"description": "fx trade"}, provider)

        expected_prompt = LABEL_PROMPT.format(description="fx trade", amount="0")
        provider.generate.assert_called_once_with(expected_prompt, max_tokens=20)

    @pytest.mark.asyncio
    async def test_empty_item_uses_all_defaults(self) -> None:
        handler = LabelJobHandler()
        provider = MagicMock()
        provider.generate.return_value = "fraud"

        result = await handler.process_item({}, provider)

        assert result == {"label": "fraud"}
