"""Focused tests for astroml.tasks.llm_jobs.explanation_job."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from astroml.tasks.llm_jobs.explanation_job import EXPLANATION_PROMPT, ExplanationJobHandler


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.generate.return_value = "This alert indicates a suspicious transfer pattern."
    return provider


@pytest.fixture
def handler():
    return ExplanationJobHandler()


class TestExplanationJobHandlerMetadata:
    def test_type_is_explanation(self, handler):
        assert handler.type == "explanation"

    def test_description_is_set(self, handler):
        assert handler.description == "Generate LLM explanations for past fraud alerts"


class TestExplanationJobHandlerProcessItem:
    @pytest.mark.asyncio
    async def test_process_item_returns_explanation_from_provider(self, handler, mock_provider):
        item = {
            "alert_id": "alert_400",
            "transaction": "tx_1001",
            "score": 0.95,
            "reason": "impossible travel",
        }

        result = await handler.process_item(item, mock_provider)

        assert result == {"explanation": "This alert indicates a suspicious transfer pattern."}

    @pytest.mark.asyncio
    async def test_process_item_formats_prompt_with_item_fields(self, handler, mock_provider):
        item = {
            "alert_id": "alert_401",
            "transaction": "tx_1002",
            "score": 0.2,
            "reason": "low risk",
        }

        await handler.process_item(item, mock_provider)

        expected_prompt = EXPLANATION_PROMPT.format(
            alert_id="alert_401",
            transaction="tx_1002",
            score=0.2,
            reason="low risk",
        )
        mock_provider.generate.assert_called_once_with(expected_prompt)

    @pytest.mark.asyncio
    async def test_process_item_uses_defaults_for_missing_fields(self, handler, mock_provider):
        result = await handler.process_item({}, mock_provider)

        call_args = mock_provider.generate.call_args
        prompt = call_args.args[0]

        assert "Alert ID: unknown" in prompt
        assert "Transaction: unknown" in prompt
        assert "Risk Score: N/A" in prompt
        assert "Reason: N/A" in prompt
        assert result == {"explanation": "This alert indicates a suspicious transfer pattern."}

    @pytest.mark.asyncio
    async def test_process_item_propagates_provider_errors(self, handler, mock_provider):
        mock_provider.generate.side_effect = RuntimeError("provider unavailable")

        with pytest.raises(RuntimeError, match="provider unavailable"):
            await handler.process_item({"alert_id": "alert_402"}, mock_provider)
