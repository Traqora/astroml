"""Empty time windows are valid snapshots, not crashes (#1160).

A zero-width range, a window with no matching rows, and an empty chunk size
must all produce an empty but well-formed snapshot. Downstream stages
(lineage, statistics, weighting) must accept that empty snapshot too.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from astroml.db.models import Base
from astroml.features.graph.snapshot import (
    Edge,
    SnapshotWindow,
    _build_snapshot_window,
    _iter_window_slices,
    iter_db_snapshot_edges,
    iter_db_snapshots,
    snapshot_last_n_days,
    snapshot_lineage,
    window_snapshot,
)
from astroml.features.graph.statistics import compute_snapshot_stats
from astroml.features.graph.weights import build_weighted_snapshot

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
T1 = T0 + timedelta(days=1)
DAY = timedelta(days=1)


@pytest.fixture()
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    yield db
    db.close()
    engine.dispose()


class TestWindowSlicePolicy:
    def test_zero_width_range_yields_one_empty_window(self):
        assert list(_iter_window_slices(T0, T0, DAY, DAY)) == [(0, T0, T0)]

    def test_normal_range_is_unchanged(self):
        assert list(_iter_window_slices(T0, T0 + timedelta(days=1, hours=6), DAY, DAY)) == [
            (0, T0, T0 + DAY),
            (1, T0 + DAY, T0 + timedelta(days=1, hours=6)),
        ]

    def test_rolling_range_is_unchanged(self):
        slices = list(
            _iter_window_slices(T0, T0 + timedelta(hours=12), DAY, timedelta(hours=6))
        )
        assert [start for _, start, _ in slices] == [
            T0,
            T0 + timedelta(hours=6),
        ]

    def test_inverted_range_is_still_empty(self):
        assert list(_iter_window_slices(T0 + DAY, T0, DAY, DAY)) == []


class TestEmptyDbWindows:
    def test_zero_width_range_yields_one_empty_window(self, session):
        windows = list(
            iter_db_snapshots(
                window="1d", t0=T0, t_now=T0, session=session, chunk_size=10
            )
        )

        assert len(windows) == 1
        window = windows[0]
        assert (window.index, window.start, window.end) == (0, T0, T0)
        assert window.edges == []
        assert window.nodes == set()

    def test_zero_width_range_streams_one_empty_edge_iterator(self, session):
        pairs = list(
            iter_db_snapshot_edges(
                window="1d", t0=T0, t_now=T0, session=session, chunk_size=10
            )
        )

        assert len(pairs) == 1
        meta, edges = pairs[0]
        assert (meta.index, meta.start, meta.end) == (0, T0, T0)
        assert list(edges) == []

    def test_empty_database_yields_no_windows(self, session):
        assert list(iter_db_snapshots(window="1d", session=session, chunk_size=10)) == []

    def test_empty_chunk_size_does_not_crash(self, session):
        windows = list(
            iter_db_snapshots(
                window="1d", t0=T0, t_now=T1, session=session, chunk_size=0
            )
        )
        assert len(windows) == 1
        assert windows[0].edges == []


class _EmptyResult:
    def yield_per(self, size):
        assert size > 0, "yield_per(0) is invalid"
        return iter(())


class _EmptySession:
    def __init__(self):
        self.closed = 0

    def execute(self, _query):
        return _EmptyResult()

    def close(self):
        self.closed += 1


def test_build_window_with_zero_chunk_size_returns_empty_window(monkeypatch):
    session = _EmptySession()
    monkeypatch.setattr("astroml.db.session.get_session", lambda: session)

    window = _build_snapshot_window(0, T0, T1, chunk_size=0, t_now=T1)

    assert window.edges == []
    assert window.nodes == set()
    assert session.closed == 1


class TestEmptySnapshotDownstream:
    def test_in_memory_window_handles_empty_edges(self):
        nodes, edges = window_snapshot.__wrapped__([], 10, 10, presorted=True)
        assert nodes == set()
        assert edges == []

    def test_last_n_days_handles_empty_edges(self):
        nodes, edges = snapshot_last_n_days.__wrapped__([], now_ts=100, days=7)
        assert nodes == set()
        assert edges == []

    def test_lineage_of_an_empty_window_is_valid(self):
        lineage = snapshot_lineage(
            SnapshotWindow(index=0, start=T0, end=T0, edges=[], nodes=set())
        )
        assert lineage.edge_count == 0
        assert lineage.node_count == 0
        assert lineage.first_timestamp is None
        assert lineage.last_timestamp is None
        assert lineage.temporal_order_valid is True

    def test_statistics_of_an_empty_snapshot(self):
        stats = compute_snapshot_stats([], index=0, window_start=T0, window_end=T0)
        assert stats.num_nodes == 0
        assert stats.num_edges == 0
        assert stats.density == 0.0
        assert stats.temporal.span_seconds == 0

    def test_weighting_an_empty_snapshot(self):
        weighted = build_weighted_snapshot([])
        assert weighted.nodes == ()
        assert len(weighted) == 0

    def test_invalid_window_size_is_still_rejected(self):
        with pytest.raises(ValueError):
            list(_iter_window_slices(T0, T1, timedelta(0), timedelta(0)))
