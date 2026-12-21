"""Payment edges built from normalized transaction records (#1155).

The graph's edge rules -- receiver present, no self-payment, UTC epoch
timestamp -- live in ``payment_edge`` so every builder applies the same ones.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import pytest

from astroml.features.graph.snapshot import (
    Edge,
    _epoch_seconds,
    edges_from_payment_rows,
    payment_edge,
)

UTC_NOON = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)


def _row(sender, receiver, timestamp, asset=None, amount=None):
    return type(
        "Row",
        (),
        {
            "sender": sender,
            "receiver": receiver,
            "timestamp": timestamp,
            "asset": asset,
            "amount": amount,
        },
    )()


class TestPaymentEdge:
    def test_distinct_accounts_become_a_directed_edge(self):
        assert payment_edge("GAAA", "GBBB", UTC_NOON) == Edge(
            src="GAAA", dst="GBBB", timestamp=int(UTC_NOON.timestamp())
        )

    def test_asset_and_amount_are_preserved(self):
        edge = payment_edge("GAAA", "GBBB", UTC_NOON, "USDC:GISSUER", 12.5)

        assert edge == Edge(
            src="GAAA",
            dst="GBBB",
            timestamp=int(UTC_NOON.timestamp()),
            asset="USDC:GISSUER",
            amount=12.5,
        )

    def test_missing_receiver_is_not_a_payment(self):
        assert payment_edge("GAAA", None, UTC_NOON) is None

    def test_self_payment_is_not_an_edge(self):
        assert payment_edge("GAAA", "GAAA", UTC_NOON) is None

    def test_missing_sender_is_malformed(self):
        with pytest.raises(ValueError, match="no sender"):
            payment_edge(None, "GBBB", UTC_NOON)
        with pytest.raises(ValueError, match="no sender"):
            payment_edge("   ", "GBBB", UTC_NOON)

    def test_blank_receiver_is_malformed(self):
        with pytest.raises(ValueError, match="blank receiver"):
            payment_edge("GAAA", "  ", UTC_NOON)

    def test_blank_asset_is_malformed(self):
        with pytest.raises(ValueError, match="invalid asset"):
            payment_edge("GAAA", "GBBB", UTC_NOON, "  ")

    def test_missing_timestamp_is_malformed(self):
        with pytest.raises(ValueError, match="no timestamp"):
            payment_edge("GAAA", "GBBB", None)


class TestTimestampConversion:
    def test_naive_timestamp_is_interpreted_as_utc(self):
        naive = datetime(2024, 1, 1, 12, 0)
        assert _epoch_seconds(naive) == int(UTC_NOON.timestamp())

    def test_conversion_does_not_depend_on_host_timezone(self):
        if not hasattr(time, "tzset"):
            pytest.skip("tzset is not available on this platform")

        naive = datetime(2024, 1, 1, 12, 0)
        expected = int(UTC_NOON.timestamp())
        original = os.environ.get("TZ")
        try:
            for tz in ("UTC", "America/New_York", "Asia/Kolkata"):
                os.environ["TZ"] = tz
                time.tzset()
                assert _epoch_seconds(naive) == expected
        finally:
            if original is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original
            time.tzset()


class TestEdgesFromPaymentRows:
    def test_skips_non_payment_rows_and_preserves_order(self):
        rows = iter(
            [
                _row("A", "B", UTC_NOON),
                _row("B", None, UTC_NOON),  # no counterparty
                _row("C", "C", UTC_NOON),  # self-payment
                _row("D", "E", UTC_NOON),
            ]
        )

        assert list(edges_from_payment_rows(rows)) == [
            Edge(src="A", dst="B", timestamp=int(UTC_NOON.timestamp())),
            Edge(src="D", dst="E", timestamp=int(UTC_NOON.timestamp())),
        ]

    def test_accepts_mapping_rows(self):
        rows = iter(
            [
                {
                    "sender": "A",
                    "receiver": "B",
                    "timestamp": UTC_NOON,
                    "asset": "USDC:GISSUER",
                    "amount": 4.25,
                }
            ]
        )

        assert list(edges_from_payment_rows(rows)) == [
            Edge(
                src="A",
                dst="B",
                timestamp=int(UTC_NOON.timestamp()),
                asset="USDC:GISSUER",
                amount=4.25,
            )
        ]

    def test_empty_input_yields_nothing(self):
        assert list(edges_from_payment_rows(iter([]))) == []

    def test_malformed_row_raises_instead_of_being_dropped(self):
        with pytest.raises(ValueError, match="no sender"):
            list(edges_from_payment_rows(iter([_row(None, "B", UTC_NOON)])))
