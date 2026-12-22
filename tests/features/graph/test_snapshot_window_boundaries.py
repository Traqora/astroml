"""Window boundary definition for graph snapshots (#1154).

Every DB-backed builder must agree on where one window ends and the next
begins. ``iter_window_bounds`` is that single definition: half-open
``[start, end)`` windows, with the final window's end (``t_now``) included.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from astroml.db.models import Base, NormalizedTransaction
from astroml.features.graph.snapshot import (
    SnapshotWindowError,
    WindowBounds,
    iter_db_snapshots,
    iter_window_bounds,
)

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def _bounds(t0, t_now, window="1d", step=None):
    return list(iter_window_bounds(t0, t_now, window, step))


class TestWindowBounds:
    def test_non_overlapping_windows_tile_the_range(self):
        result = _bounds(T0, T0 + timedelta(days=2, hours=12))

        assert [(b.index, b.start, b.end, b.is_final) for b in result] == [
            (0, T0, T0 + DAY, False),
            (1, T0 + DAY, T0 + 2 * DAY, False),
            (2, T0 + 2 * DAY, T0 + timedelta(days=2, hours=12), True),
        ]

    def test_adjacent_windows_share_an_endpoint_without_double_counting(self):
        first, second = _bounds(T0, T0 + 2 * DAY)[:2]
        boundary = first.end

        assert boundary == second.start
        assert not first.contains(boundary)
        assert second.contains(boundary)

    def test_final_window_includes_t_now(self):
        final = _bounds(T0, T0 + timedelta(hours=5))[-1]

        assert final.is_final
        assert final.end == T0 + timedelta(hours=5)
        assert final.contains(final.end)

    def test_rolling_windows_overlap(self):
        result = _bounds(T0, T0 + timedelta(days=1, hours=12), window="1d", step="12h")

        assert [b.start for b in result] == [
            T0,
            T0 + timedelta(hours=12),
            T0 + DAY,
        ]
        assert [b.end for b in result] == [
            T0 + DAY,
            T0 + timedelta(days=1, hours=12),
            T0 + timedelta(days=1, hours=12),
        ]
        assert [b.is_final for b in result] == [False, True, True]

    def test_exact_multiple_has_no_extra_window(self):
        assert len(_bounds(T0, T0 + 2 * DAY)) == 2

    def test_zero_width_range_has_no_windows(self):
        assert _bounds(T0, T0) == []

    def test_inverted_range_is_rejected(self):
        with pytest.raises(SnapshotWindowError) as excinfo:
            _bounds(T0 + DAY, T0)
        assert excinfo.value.problem.type.endswith("/invalid-window-bounds")

    @pytest.mark.parametrize("window", ["0d", "-1h", "", "7x", "d"])
    def test_invalid_window_size_is_rejected(self, window):
        with pytest.raises(ValueError):
            _bounds(T0, T0 + DAY, window=window)

    def test_invalid_step_is_rejected(self):
        with pytest.raises(ValueError):
            _bounds(T0, T0 + DAY, window="1d", step="0h")

    def test_window_bounds_is_a_value_type(self):
        assert WindowBounds(0, T0, T0 + DAY, False) == WindowBounds(0, T0, T0 + DAY, False)


class TestBuildersUseTheDefinition:
    @pytest.fixture()
    def session(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        for hours in (1, 25, 49):
            db.add(
                NormalizedTransaction(
                    transaction_hash="a" * 64,
                    sender="GAAA",
                    receiver="GBBB",
                    asset="native",
                    amount=1.0,
                    timestamp=(T0 + timedelta(hours=hours)).replace(tzinfo=None),
                )
            )
        db.commit()
        yield db
        db.close()
        engine.dispose()

    def test_iter_db_snapshots_uses_the_same_bounds(self, session):
        t_now = T0 + timedelta(days=2, hours=12)
        windows = list(
            iter_db_snapshots(window="1d", t0=T0, t_now=t_now, session=session, chunk_size=10)
        )

        assert [(w.index, w.start, w.end) for w in windows] == [
            (b.index, b.start, b.end) for b in _bounds(T0, t_now)
        ]

    def test_iter_db_snapshots_rejects_an_inverted_range(self, session):
        with pytest.raises(SnapshotWindowError):
            list(
                iter_db_snapshots(
                    window="1d", t0=T0 + DAY, t_now=T0, session=session, chunk_size=10
                )
            )
