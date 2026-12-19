"""Focused unit tests for ``astroml.llm.blockchain_context`` (issue #1362)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pytest

import astroml.llm.blockchain_context as bc_module
from astroml.llm import BlockchainContextBuilder as ExportedBuilder
from astroml.llm.blockchain_context import BlockchainContextBuilder

FIXED_NOW = datetime(2026, 6, 15, 12, 0, 0)


class _FixedDateTime(datetime):
    """Deterministic datetime replacement with a fixed ``now()``."""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return FIXED_NOW if tz is None else FIXED_NOW.replace(tzinfo=tz)


@pytest.fixture
def freeze_now(monkeypatch: pytest.MonkeyPatch) -> datetime:
    """Freeze ``datetime.now()`` inside ``astroml.llm.blockchain_context``."""
    monkeypatch.setattr(bc_module, "datetime", _FixedDateTime)
    return FIXED_NOW


def _make_tx(
    days_ago: int,
    *,
    amount: float = 10.0,
    from_address: str | None = "GADDR_A",
    to_address: str | None = "GADDR_B",
    hours_offset: int = 0,
) -> dict[str, object]:
    ts = FIXED_NOW - timedelta(days=days_ago) + timedelta(hours=hours_offset)
    return {
        "timestamp": ts.isoformat(),
        "amount": amount,
        "from_address": from_address,
        "to_address": to_address,
    }


class TestBlockchainContextBuilderInitAndExport:
    """Construction defaults, custom settings, and package export."""

    def test_lazy_package_export_matches_module_class(self) -> None:
        assert ExportedBuilder is BlockchainContextBuilder

    def test_default_parameters(self) -> None:
        builder = BlockchainContextBuilder()
        assert builder.token_limit == 4000
        assert builder.recent_detailed_days == 7
        assert builder.group_size == 7

    def test_custom_parameters(self) -> None:
        builder = BlockchainContextBuilder(token_limit=512, recent_detailed_days=3, group_size=5)
        assert builder.token_limit == 512
        assert builder.recent_detailed_days == 3
        assert builder.group_size == 5


class TestAnalyzeTokenSize:
    """Boundary tests for rough token size estimation (~4 chars/token)."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("", 1),
            ("a", 1),
            ("abc", 1),
            ("abcd", 1),
            ("abcdefg", 1),
            ("abcdefgh", 2),
            ("x" * 100, 25),
            ("x" * 103, 25),
            ("x" * 104, 26),
        ],
    )
    def test_token_estimation_boundaries(self, text: str, expected: int) -> None:
        builder = BlockchainContextBuilder()
        assert builder.analyze_token_size(text) == expected


class TestSummarizeByDay:
    """Daily aggregation, cutoff filtering, sorting, and malformed inputs."""

    def test_empty_input_returns_empty_list(self, freeze_now: datetime) -> None:
        builder = BlockchainContextBuilder()
        assert builder.summarize_by_day(7, []) == []

    def test_groups_sorts_sums_volume_and_deduplicates_addresses(
        self, freeze_now: datetime
    ) -> None:
        builder = BlockchainContextBuilder()
        raw = [
            _make_tx(1, amount=25.5, from_address="GA", to_address="GB"),
            _make_tx(3, amount=10.0, from_address="GC", to_address="GD"),
            _make_tx(1, amount=4.25, from_address="GB", to_address="GE"),
            # Self-transfer on the same day should not double-count address
            _make_tx(3, amount=5.0, from_address="GC", to_address="GC"),
        ]

        summaries = builder.summarize_by_day(5, raw)

        assert summaries == [
            {
                "day": "2026-06-12",
                "transaction_count": 2,
                "total_volume": pytest.approx(15.0),
                "unique_addresses": 2,
            },
            {
                "day": "2026-06-14",
                "transaction_count": 2,
                "total_volume": pytest.approx(29.75),
                "unique_addresses": 3,
            },
        ]

    def test_cutoff_boundary_includes_exact_cutoff_and_excludes_older(
        self, freeze_now: datetime
    ) -> None:
        builder = BlockchainContextBuilder()
        exact_cutoff = FIXED_NOW - timedelta(days=3)
        just_before_cutoff = exact_cutoff - timedelta(seconds=1)
        after_cutoff = exact_cutoff + timedelta(seconds=1)

        raw = [
            {
                "timestamp": just_before_cutoff.isoformat(),
                "amount": 999.0,
                "from_address": "GOLD",
                "to_address": "GOLD2",
            },
            {
                "timestamp": exact_cutoff.isoformat(),
                "amount": 10.0,
                "from_address": "G1",
                "to_address": "G2",
            },
            {
                "timestamp": after_cutoff.isoformat(),
                "amount": 20.0,
                "from_address": "G2",
                "to_address": "G3",
            },
        ]

        summaries = builder.summarize_by_day(3, raw)

        assert len(summaries) == 1
        assert summaries[0]["day"] == exact_cutoff.date().isoformat()
        assert summaries[0]["transaction_count"] == 2
        assert summaries[0]["total_volume"] == pytest.approx(30.0)
        assert summaries[0]["unique_addresses"] == 3

    def test_missing_optional_fields_use_safe_defaults(self, freeze_now: datetime) -> None:
        builder = BlockchainContextBuilder()
        raw = [
            {},  # missing timestamp -> now, amount -> 0, addresses -> None
            {"timestamp": FIXED_NOW.isoformat(), "from_address": "GONLY", "to_address": None},
        ]

        summaries = builder.summarize_by_day(1, raw)

        assert summaries == [
            {
                "day": FIXED_NOW.date().isoformat(),
                "transaction_count": 2,
                "total_volume": 0,
                "unique_addresses": 1,
            }
        ]

    def test_zero_days_excludes_past_transactions(self, freeze_now: datetime) -> None:
        builder = BlockchainContextBuilder()
        raw = [
            _make_tx(1, amount=50.0),
            {
                "timestamp": FIXED_NOW.isoformat(),
                "amount": 7.5,
                "from_address": "GA",
                "to_address": "GB",
            },
        ]

        summaries = builder.summarize_by_day(0, raw)

        assert len(summaries) == 1
        assert summaries[0]["day"] == FIXED_NOW.date().isoformat()
        assert summaries[0]["total_volume"] == pytest.approx(7.5)

    def test_invalid_timestamp_raises_value_error(self, freeze_now: datetime) -> None:
        builder = BlockchainContextBuilder()
        with pytest.raises(ValueError):
            builder.summarize_by_day(7, [{"timestamp": "not-an-iso-timestamp", "amount": 1}])


class TestFormattingAndCompression:
    """Text formatting and multi-day bucket compression."""

    def test_summary_to_text_formats_two_decimal_places(self) -> None:
        builder = BlockchainContextBuilder()
        text = builder._summary_to_text(
            {
                "day": "2026-06-10",
                "transaction_count": 4,
                "total_volume": 12.5,
                "unique_addresses": 3,
            }
        )
        assert text == "2026-06-10: 4 txs, volume=12.50, unique_addresses=3"

    def test_compress_data_empty_returns_empty_string(self) -> None:
        builder = BlockchainContextBuilder()
        assert builder.compress_data([]) == ""

    def test_compress_data_groups_with_remainder_and_preserves_exact_totals(self) -> None:
        builder = BlockchainContextBuilder(group_size=2)
        summaries = [
            {
                "day": "2026-06-01",
                "transaction_count": 2,
                "total_volume": 10.25,
                "unique_addresses": 3,
            },
            {
                "day": "2026-06-02",
                "transaction_count": 3,
                "total_volume": 20.50,
                "unique_addresses": 4,
            },
            {
                "day": "2026-06-03",
                "transaction_count": 1,
                "total_volume": 5.0,
                "unique_addresses": 2,
            },
            {
                "day": "2026-06-04",
                "transaction_count": 4,
                "total_volume": 14.25,
                "unique_addresses": 5,
            },
            {
                "day": "2026-06-05",
                "transaction_count": 6,
                "total_volume": 100.0,
                "unique_addresses": 8,
            },
        ]

        compressed = builder.compress_data(summaries)

        assert compressed.splitlines() == [
            "2026-06-01..2026-06-02 (2d): 5 txs, volume=30.75, unique_addresses~7",
            "2026-06-03..2026-06-04 (2d): 5 txs, volume=19.25, unique_addresses~7",
            "2026-06-05..2026-06-05 (1d): 6 txs, volume=100.00, unique_addresses~8",
        ]

    def test_compress_data_explicit_group_size_overrides_instance_default(self) -> None:
        builder = BlockchainContextBuilder(group_size=7)
        summaries = [
            {
                "day": "2026-06-01",
                "transaction_count": 1,
                "total_volume": 1.0,
                "unique_addresses": 2,
            },
            {
                "day": "2026-06-02",
                "transaction_count": 2,
                "total_volume": 2.0,
                "unique_addresses": 2,
            },
            {
                "day": "2026-06-03",
                "transaction_count": 3,
                "total_volume": 3.0,
                "unique_addresses": 2,
            },
        ]

        compressed = builder.compress_data(summaries, group_size=3)

        assert compressed == "2026-06-01..2026-06-03 (3d): 6 txs, volume=6.00, unique_addresses~6"

    def test_compress_data_zero_group_size_falls_back_to_instance_default(self) -> None:
        builder = BlockchainContextBuilder(group_size=2)
        summaries = [
            {
                "day": "2026-06-01",
                "transaction_count": 1,
                "total_volume": 1.0,
                "unique_addresses": 1,
            },
            {
                "day": "2026-06-02",
                "transaction_count": 1,
                "total_volume": 2.0,
                "unique_addresses": 1,
            },
        ]

        compressed = builder.compress_data(summaries, group_size=0)

        assert compressed == "2026-06-01..2026-06-02 (2d): 2 txs, volume=3.00, unique_addresses~2"


class TestBuildContext:
    """End-to-end token-budgeted context assembly across all compression tiers."""

    def test_empty_raw_data_returns_empty_string(self, freeze_now: datetime) -> None:
        builder = BlockchainContextBuilder(token_limit=100)
        assert builder.build_context(7, []) == ""

    def test_fits_within_budget_returns_detailed_lines_without_compression(
        self, freeze_now: datetime, caplog: pytest.LogCaptureFixture
    ) -> None:
        builder = BlockchainContextBuilder(token_limit=500, recent_detailed_days=2, group_size=2)
        raw = [_make_tx(d, amount=float(d + 1)) for d in range(4)]

        with caplog.at_level(logging.WARNING, logger=bc_module.logger.name):
            result = builder.build_context(10, raw)

        lines = result.splitlines()
        assert len(lines) == 4
        assert all(".." not in line for line in lines)
        assert lines[0].startswith("2026-06-12:")
        assert lines[-1].startswith("2026-06-15:")
        assert caplog.records == []

    def test_over_budget_with_no_older_days_returns_recent_detailed_text(
        self, freeze_now: datetime, caplog: pytest.LogCaptureFixture
    ) -> None:
        # 3 daily lines (~160 chars -> ~40 tokens) exceed token_limit=5,
        # but recent_detailed_days=5 leaves older=[].
        builder = BlockchainContextBuilder(token_limit=5, recent_detailed_days=5, group_size=2)
        raw = [_make_tx(d, amount=10.0) for d in range(3)]

        with caplog.at_level(logging.WARNING, logger=bc_module.logger.name):
            result = builder.build_context(10, raw)

        lines = result.splitlines()
        assert len(lines) == 3
        assert all(".." not in line for line in lines)
        assert caplog.records == []

    def test_over_budget_compresses_older_days_and_keeps_recent_detailed(
        self, freeze_now: datetime, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [_make_tx(d, amount=10.0) for d in range(6)]
        probe = BlockchainContextBuilder(token_limit=10000, recent_detailed_days=2, group_size=2)
        summaries = probe.summarize_by_day(10, raw)
        detailed_tokens = probe.analyze_token_size(
            "\n".join(probe._summary_to_text(s) for s in summaries)
        )
        hybrid_text = (
            probe.compress_data(summaries[:-2])
            + "\n"
            + "\n".join(probe._summary_to_text(s) for s in summaries[-2:])
        )
        hybrid_tokens = probe.analyze_token_size(hybrid_text)
        assert hybrid_tokens < detailed_tokens

        builder = BlockchainContextBuilder(
            token_limit=hybrid_tokens, recent_detailed_days=2, group_size=2
        )

        with caplog.at_level(logging.WARNING, logger=bc_module.logger.name):
            result = builder.build_context(10, raw)

        assert result == hybrid_text
        lines = result.splitlines()
        assert len(lines) == 4
        assert ".." in lines[0] and "(2d):" in lines[0]
        assert ".." in lines[1] and "(2d):" in lines[1]
        assert ".." not in lines[2] and lines[2].startswith("2026-06-14:")
        assert ".." not in lines[3] and lines[3].startswith("2026-06-15:")
        assert caplog.records == []

    def test_zero_recent_detailed_days_compresses_without_trailing_newline(
        self, freeze_now: datetime, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [_make_tx(d, amount=5.0) for d in range(4)]
        probe = BlockchainContextBuilder(token_limit=10000, recent_detailed_days=0, group_size=2)
        summaries = probe.summarize_by_day(10, raw)
        expected_compressed = probe.compress_data(summaries)
        compressed_tokens = probe.analyze_token_size(expected_compressed)

        builder = BlockchainContextBuilder(
            token_limit=compressed_tokens, recent_detailed_days=0, group_size=2
        )

        with caplog.at_level(logging.WARNING, logger=bc_module.logger.name):
            result = builder.build_context(10, raw)

        assert result == expected_compressed
        assert not result.endswith("\n")
        assert caplog.records == []

    def test_still_over_budget_after_compression_logs_warning_and_falls_back_to_full_aggregation(
        self, freeze_now: datetime, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [_make_tx(d, amount=10.0) for d in range(6)]
        builder = BlockchainContextBuilder(token_limit=1, recent_detailed_days=2, group_size=3)

        with caplog.at_level(logging.WARNING, logger=bc_module.logger.name):
            result = builder.build_context(10, raw)

        lines = result.splitlines()
        assert len(lines) == 2
        assert lines[0] == "2026-06-10..2026-06-12 (3d): 3 txs, volume=30.00, unique_addresses~6"
        assert lines[1] == "2026-06-13..2026-06-15 (3d): 3 txs, volume=30.00, unique_addresses~6"
        assert len(caplog.records) == 1
        assert "token_limit=1" in caplog.records[0].message
        assert "full aggregation" in caplog.records[0].message
