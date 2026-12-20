"""Focused tests for astroml.llm.blockchain_context (issue #1362).

All inputs are built relative to the current time, so results do not depend
on when the suite runs. No network or external services are used.
"""

from datetime import datetime, timedelta

import pytest

from astroml.llm.blockchain_context import BlockchainContextBuilder


def _tx(days_ago: float, amount: float, sender: str = "GA", receiver: str = "GB") -> dict:
    ts = datetime.now() - timedelta(days=days_ago)
    return {
        "timestamp": ts.isoformat(),
        "amount": amount,
        "from_address": sender,
        "to_address": receiver,
    }


class TestAnalyzeTokenSize:
    def test_estimates_roughly_four_characters_per_token(self):
        assert BlockchainContextBuilder().analyze_token_size("x" * 40) == 10

    def test_never_returns_less_than_one(self):
        assert BlockchainContextBuilder().analyze_token_size("") == 1
        assert BlockchainContextBuilder().analyze_token_size("ab") == 1


class TestSummarizeByDay:
    def test_groups_transactions_by_day_and_sums_volume(self):
        builder = BlockchainContextBuilder()
        raw = [
            _tx(0.1, 5.0, "GA", "GB"),
            _tx(0.1, 2.5, "GA", "GC"),
            _tx(1.2, 1.0, "GD", "GA"),
        ]
        summaries = builder.summarize_by_day(7, raw)

        assert len(summaries) == 2
        totals = {s["day"]: s for s in summaries}
        same_day = totals[max(totals)]  # most recent day holds the two same-day rows
        assert same_day["transaction_count"] == 2
        assert same_day["total_volume"] == pytest.approx(7.5)
        assert same_day["unique_addresses"] == 3  # GA, GB, GC

    def test_excludes_transactions_older_than_the_window(self):
        builder = BlockchainContextBuilder()
        summaries = builder.summarize_by_day(7, [_tx(30, 9.0), _tx(0.5, 1.0)])
        assert sum(s["transaction_count"] for s in summaries) == 1

    def test_empty_input_gives_no_summaries(self):
        assert BlockchainContextBuilder().summarize_by_day(7, []) == []

    def test_missing_timestamp_is_treated_as_now(self):
        builder = BlockchainContextBuilder()
        summaries = builder.summarize_by_day(7, [{"amount": 3, "from_address": "GA", "to_address": "GB"}])
        assert summaries and summaries[0]["transaction_count"] == 1

    def test_missing_addresses_are_not_counted_as_unique(self):
        builder = BlockchainContextBuilder()
        raw = [{"timestamp": datetime.now().isoformat(), "amount": 1}]
        summary = builder.summarize_by_day(7, raw)[0]
        assert summary["unique_addresses"] == 0


class TestCompressData:
    def test_groups_days_and_keeps_totals_exact(self):
        builder = BlockchainContextBuilder()
        summaries = [
            {"day": f"2026-01-0{i}", "transaction_count": 2, "total_volume": 1.5, "unique_addresses": 3}
            for i in range(1, 6)
        ]
        text = builder.compress_data(summaries, group_size=2)
        lines = text.splitlines()

        assert len(lines) == 3  # 2 + 2 + 1 days
        assert lines[0].startswith("2026-01-01..2026-01-02 (2d): 4 txs, volume=3.00")
        assert lines[-1].startswith("2026-01-05..2026-01-05 (1d): 2 txs")

    def test_uses_default_group_size_when_none_given(self):
        builder = BlockchainContextBuilder(group_size=3)
        summaries = [
            {"day": f"2026-02-{d:02d}", "transaction_count": 1, "total_volume": 1.0, "unique_addresses": 1}
            for d in range(1, 7)
        ]
        assert len(builder.compress_data(summaries).splitlines()) == 2


class TestBuildContext:
    def test_returns_detailed_text_when_it_fits_the_budget(self):
        builder = BlockchainContextBuilder(token_limit=10_000)
        context = builder.build_context(7, [_tx(0.5, 1.0), _tx(2.5, 2.0)])
        assert context.count("\n") == 1  # two day lines, one per day
        assert "txs" in context

    def test_compresses_older_days_when_detail_exceeds_budget(self):
        builder = BlockchainContextBuilder(token_limit=30, recent_detailed_days=1, group_size=3)
        raw = [_tx(d + 0.5, 1.0) for d in range(6)]
        context = builder.build_context(7, raw)

        assert ".." in context  # older days were grouped into a range line
        assert context.splitlines()[-1].count("txs") == 1  # most recent day is still detailed

    def test_falls_back_to_full_aggregation_when_still_over_budget(self, caplog):
        builder = BlockchainContextBuilder(token_limit=1, recent_detailed_days=1, group_size=2)
        raw = [_tx(d + 0.5, 1.0) for d in range(6)]
        with caplog.at_level("WARNING"):
            context = builder.build_context(7, raw)

        assert "falling back to full aggregation" in caplog.text
        assert ".." in context

    def test_returns_empty_string_when_there_is_no_activity(self):
        assert BlockchainContextBuilder().build_context(7, []) == ""

    def test_recent_only_when_there_are_no_older_days(self):
        builder = BlockchainContextBuilder(token_limit=1, recent_detailed_days=10)
        context = builder.build_context(7, [_tx(0.5, 1.0)])
        assert ".." not in context
        assert "txs" in context
