"""Focused tests for astroml.tasks.llm_jobs.report_job."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from astroml.tasks.llm_jobs.report_job import REPORT_PROMPT, ReportJobHandler


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.generate.return_value = "Generated monthly report."
    return provider


@pytest.fixture
def handler():
    return ReportJobHandler()


class TestReportJobHandlerMetadata:
    def test_type_is_report(self, handler):
        assert handler.type == "report"

    def test_description_is_set(self, handler):
        assert handler.description == "Batch generate monthly reports"


class TestReportJobHandlerProcessItem:
    @pytest.mark.asyncio
    async def test_process_item_returns_report_from_provider(self, handler, mock_provider):
        item = {
            "month": "2026-01",
            "total_tx": 1200,
            "volume": "500000",
            "alerts": 3,
            "categories": "groceries, travel",
        }

        result = await handler.process_item(item, mock_provider)

        assert result == {"report": "Generated monthly report."}

    @pytest.mark.asyncio
    async def test_process_item_formats_prompt_with_item_fields(self, handler, mock_provider):
        item = {
            "month": "2026-02",
            "total_tx": 50,
            "volume": "1000",
            "alerts": 1,
            "categories": "electronics",
        }

        await handler.process_item(item, mock_provider)

        expected_prompt = REPORT_PROMPT.format(
            month="2026-02",
            total_tx=50,
            volume="1000",
            alerts=1,
            categories="electronics",
        )
        mock_provider.generate.assert_called_once_with(expected_prompt, max_tokens=500)

    @pytest.mark.asyncio
    async def test_process_item_uses_defaults_for_missing_fields(self, handler, mock_provider):
        result = await handler.process_item({}, mock_provider)

        call_args = mock_provider.generate.call_args
        prompt = call_args.args[0]

        assert "unknown" in prompt
        assert "Total Transactions: 0" in prompt
        assert "Fraud Alerts: 0" in prompt
        assert "N/A" in prompt
        assert result == {"report": "Generated monthly report."}

    @pytest.mark.asyncio
    async def test_process_item_propagates_provider_errors(self, handler, mock_provider):
        mock_provider.generate.side_effect = RuntimeError("provider unavailable")

        with pytest.raises(RuntimeError, match="provider unavailable"):
            await handler.process_item({"month": "2026-03"}, mock_provider)
