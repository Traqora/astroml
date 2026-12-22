"""Time-windowed graph snapshot construction — issue #732.

Ordering contract
-----------------
A snapshot is consumed by a temporal model as a *sequence*, so every edge list
this module produces is ordered by time, and the order is reproducible: the
same rows always come back in the same sequence, whichever plan the database
happened to pick.

Inside the database that order is the blockchain's own total order —
``(timestamp, ledger_sequence, operation_id, hop_index, id)``.  A timestamp
alone is not enough to sort by: a Stellar ledger closes all of its operations
in the same second, so a large group of rows shares a timestamp, and leaving
those ties unordered made two runs over unchanged data disagree on the order of
the edges inside the window.  ``ledger_sequence`` — recovered from the
operation's toid, see :mod:`astroml.ingestion.parsers` — is the tiebreaker that
matches how the chain itself ordered the activity; ``operation_id`` and
``hop_index`` order the several rows written for one operation, and ``id``
settles what remains for rows recorded before the natural key existed.

For edge lists built in memory, the same contract is enforced on the
``presorted`` argument of :func:`window_snapshot`.  That argument is a promise
from the caller, and a broken promise silently returned the wrong window
because the binary search ran over an unsorted array; it now raises
:class:`SnapshotOrderingError`.

Lineage
-------
:func:`snapshot_lineage` (and :meth:`SnapshotWindow.lineage`) exposes the
provenance of a built window — its source table, time bounds, counts, ordering
contract and whether the payload honours it — without copying the edge list.
This is the record downstream lineage/audit tooling should persist; it is a
pure function of the window, so rebuilding the same window yields the same
lineage (and the same default ``snapshot_id``).

Environment drift
-----------------
Snapshot construction reads its database URL, cache backend and window
defaults from the environment.  When those values diverge between the
training, backfill and serving hosts the *same* window can be built from a
different database or cache.  See ``docs/environment-drift.md`` for the
reference matrix and drift checks; :class:`SnapshotLineage` records the
window itself so two environments can be compared after the fact.
"""

from __future__ import annotations

import bisect
import logging
import time
import uuid
from collections.abc import Generator, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import islice
from typing import Any

from ...cache import cached_graph_snapshot
from ...storage.artifact_metadata import detect_git_commit

logger = logging.getLogger(__name__)

# Issue #199 — default chunk size for the streaming graph builder. SQLAlchemy
# fetches rows from the DB in batches of this many; the iterator yields each
# edge individually so callers never see a fully-materialised window list.
DEFAULT_STREAM_CHUNK_SIZE = 5_000

# Source table and total-order columns every DB-backed snapshot is built from.
# Kept as plain names (rather than ORM columns) so the lineage record is a pure,
# serialisable value that does not import the database layer.
SNAPSHOT_SOURCE = "normalized_transactions"
SNAPSHOT_ORDER_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "ledger_sequence",
    "operation_id",
    "hop_index",
    "id",
)

# RFC 7807 (application/problem+json) "type" base for this module's problems
# — issue #949. These raise sites previously raised bare ``ValueError``s
# with only a free-text message, so a caller that surfaced the error at an
# API boundary had nothing structured to render as a problem-details
# response. See :class:`SnapshotWindowError`.
_PROBLEM_TYPE_BASE = "https://astroml.dev/problems/graph-snapshot"


@dataclass(frozen=True)
class ProblemDetail:
    """RFC 7807 ``application/problem+json`` payload (issue #949).

    Field names and semantics follow RFC 7807 §3.1:

    - ``type``: a URI identifying the problem type (not necessarily
      dereferenceable); stable per distinct failure kind so clients can
      branch on it without parsing ``detail``.
    - ``title``: short, human-readable summary, constant per ``type``.
    - ``status``: the HTTP status code an API layer should map this to.
    - ``detail``: human-readable explanation specific to this occurrence.
    - ``instance``: a URI identifying this specific occurrence; defaults to
      a freshly generated URN so repeated failures are distinguishable in
      logs even without a request URL to anchor to.
    """

    type: str
    title: str
    status: int
    detail: str
    instance: str = field(default_factory=lambda: f"urn:uuid:{uuid.uuid4()}")

    def to_dict(self) -> dict[str, Any]:
        """Return the RFC 7807 member set as a plain dict, ready to serialize
        as ``application/problem+json``."""
        return {
            "type": self.type,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "instance": self.instance,
        }


class SnapshotWindowError(ValueError):
    """A graph-snapshot windowing error with an attached RFC 7807 problem detail.

    Subclasses :class:`ValueError` so existing ``except ValueError`` call
    sites (and bare ``except Exception``) keep working unchanged; the
    difference is ``problem`` now carries structured, machine-readable
    detail an API boundary can render as ``application/problem+json``
    instead of only a free-text ``str(exc)``.
    """

    def __init__(self, problem: ProblemDetail) -> None:
        super().__init__(problem.detail)
        self.problem = problem

    def to_problem_detail(self) -> dict[str, Any]:
        """Convenience accessor for ``self.problem.to_dict()``."""
        return self.problem.to_dict()


def _invalid_window_bounds_error(start_ts: int, end_ts: int) -> SnapshotWindowError:
    return SnapshotWindowError(
        ProblemDetail(
            type=f"{_PROBLEM_TYPE_BASE}/invalid-window-bounds",
            title="Invalid snapshot window bounds",
            status=400,
            detail=f"start_ts must be <= end_ts (got start_ts={start_ts}, end_ts={end_ts})",
        )
    )


def _invalid_datetime_window_bounds_error(t0: datetime, t_now: datetime) -> SnapshotWindowError:
    return SnapshotWindowError(
        ProblemDetail(
            type=f"{_PROBLEM_TYPE_BASE}/invalid-window-bounds",
            title="Invalid snapshot window bounds",
            status=400,
            detail=(
                "t0 must be <= t_now "
                f"(got t0={t0.isoformat()}, t_now={t_now.isoformat()})"
            ),
        )
    )


def _invalid_day_count_error(days: int) -> SnapshotWindowError:
    return SnapshotWindowError(
        ProblemDetail(
            type=f"{_PROBLEM_TYPE_BASE}/invalid-day-count",
            title="Invalid snapshot day count",
            status=400,
            detail=f"days must be >= 1 (got days={days})",
        )
    )


def _unknown_window_unit_error(window: str, unit: str) -> SnapshotWindowError:
    return SnapshotWindowError(
        ProblemDetail(
            type=f"{_PROBLEM_TYPE_BASE}/unknown-window-unit",
            title="Unknown window size unit",
            status=400,
            detail=(
                f"Unknown window unit '{unit}' in window spec '{window}'. "
                "Use 'd' (days), 'h' (hours), or 's' (seconds)."
            ),
        )
    )


def _malformed_window_spec_error(window: str) -> SnapshotWindowError:
    return SnapshotWindowError(
        ProblemDetail(
            type=f"{_PROBLEM_TYPE_BASE}/malformed-window-spec",
            title="Malformed window size specification",
            status=400,
            detail=(
                f"Could not parse window spec '{window}'. Expected a numeric "
                "value followed by 'd' (days), 'h' (hours), or 's' (seconds), "
                "e.g. '7d', '24h', '3600s'."
            ),
        )
    )


# Issue #972 — bounded retry for the DB-backed window builder used by the
# ThreadPoolExecutor/joblib orchestration paths below (see "Parallel
# snapshot construction"). A single transient DB failure (e.g. a dropped
# connection) previously aborted the whole parallel backfill; retrying a
# few times with backoff lets the orchestration recover from blips instead
# of failing the entire run.
DEFAULT_SNAPSHOT_BUILD_MAX_RETRIES = 3
DEFAULT_SNAPSHOT_BUILD_RETRY_BASE_DELAY = 0.5  # seconds


def _mask_account_id(value: str) -> str:
    """Mask a Stellar account/address identifier for safe logging.

    Account identifiers are graph node labels and, per the project's PII
    handling standard, must never appear in full in logs. Keeps a short,
    non-identifying prefix/suffix for debuggability while redacting the
    middle of the value.
    """
    if not value:
        return value
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}…{value[-4:]}"


@dataclass(frozen=True, repr=False)
class Edge:
    src: str
    dst: str
    # Epoch seconds for efficient comparisons; can be any monotonic numeric timestamp.
    timestamp: int
    asset: str = "UNKNOWN"
    amount: float | None = None

    def __repr__(self) -> str:
        """Mask src/dst so accidentally logging an Edge can't leak account ids."""
        return (
            f"Edge(src={_mask_account_id(self.src)!r}, "
            f"dst={_mask_account_id(self.dst)!r}, timestamp={self.timestamp!r}, "
            f"asset={self.asset!r}, amount={self.amount!r})"
        )


def _epoch_seconds(moment: datetime) -> int:
    """Epoch seconds for a database timestamp.

    ``normalized_transactions.timestamp`` is naive UTC by convention. Calling
    ``datetime.timestamp()`` on a naive datetime interprets it in the host's
    local timezone, so the same row produced different edge timestamps on
    hosts with different ``TZ`` settings. Attaching UTC first makes the
    conversion a property of the data instead.
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp())


def _row_value(row: Any, name: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(name)
    return getattr(row, name, None)


def payment_edge(
    sender: str | None,
    receiver: str | None,
    timestamp: datetime | None,
    asset: str | None = None,
    amount: float | None = None,
) -> Edge | None:
    """Build the graph edge for one normalized payment row, if it is one.

    The rules that define the graph live here rather than only in each SQL
    query, so a caller that hands over rows directly gets the same graph:

    * no receiver -> ``None``: a contract call or similar is not a payment;
    * sender == receiver -> ``None``: self-payments are not edges (a self-loop
      makes degree-based features lie);
        * otherwise a directed ``sender -> receiver`` edge stamped with the
            ledger close time as UTC epoch seconds and carrying its canonical asset.

    Args:
        sender: Source account address.
        receiver: Destination account address, or None.
        timestamp: Ledger close time (naive UTC or timezone-aware).
        asset: Canonical asset identity, or None for legacy rows without one.
        amount: Normalized transfer amount when available.

    Returns:
        The edge, or ``None`` when the row does not describe a payment
        between two distinct accounts.

    Raises:
        ValueError: ``sender`` is missing/blank, ``receiver`` or asset is
            blank, the asset is non-string, or ``timestamp`` is missing.
    """
    if sender is None or not str(sender).strip():
        raise ValueError("payment row has no sender")
    if receiver is not None and not str(receiver).strip():
        raise ValueError("payment row has a blank receiver")
    if receiver is None or sender == receiver:
        return None
    if timestamp is None:
        raise ValueError("payment row has no timestamp")
    if asset is not None and (not isinstance(asset, str) or not asset.strip()):
        raise ValueError("payment row has an invalid asset")
    return Edge(
        src=sender,
        dst=receiver,
        timestamp=_epoch_seconds(timestamp),
        asset=asset or "UNKNOWN",
        amount=amount,
    )


def edges_from_payment_rows(rows: Iterator[Any]) -> Iterator[Edge]:
    """Yield the payment edges of ``rows``, in the order the rows arrive.

    Rows may be ORM objects, SQLAlchemy rows or mappings carrying
    ``sender``, ``receiver`` and ``timestamp`` and optionally ``asset`` and
    ``amount``. Older rows without asset identity use ``UNKNOWN``. Non-payment
    rows are skipped (see :func:`payment_edge`); malformed ones raise
    ``ValueError`` rather than silently disappearing.
    """
    for row in rows:
        edge = payment_edge(
            _row_value(row, "sender"),
            _row_value(row, "receiver"),
            _row_value(row, "timestamp"),
            _row_value(row, "asset"),
            _row_value(row, "amount"),
        )
        if edge is not None:
            yield edge


class SnapshotOrderingError(ValueError):
    """Raised when a snapshot's edges are not in non-decreasing time order.

    Subclasses :class:`ValueError` so callers that already guard
    :func:`window_snapshot` against bad arguments keep catching it.
    """


def _first_inversion(edges: Sequence[Edge]) -> int:
    """Index of the first edge that goes backwards in time, or ``-1``.

    ``zip`` + ``islice`` walks the sequence without slicing it, so checking a
    large edge list does not allocate a second copy of it.
    """
    for i, (current, following) in enumerate(zip(edges, islice(edges, 1, None))):
        if current.timestamp > following.timestamp:
            return i
    return -1


def validate_temporal_order(edges: Sequence[Edge], *, context: str = "edges") -> None:
    """Raise :class:`SnapshotOrderingError` unless ``edges`` is time-ordered.

    An edge list is time-ordered when each edge's timestamp is greater than or
    equal to the previous one — ties are allowed, and are expected: every
    operation a ledger closes carries that ledger's timestamp.

    Args:
        edges: The edges to check, in the order a model would consume them.
        context: What is being checked, used in the error message.

    Raises:
        SnapshotOrderingError: The first edge that moves backwards in time.
    """
    index = _first_inversion(edges)
    if index < 0:
        return
    current, following = edges[index], edges[index + 1]
    raise SnapshotOrderingError(
        f"{context} are not ordered by timestamp: index {index} is at "
        f"{current.timestamp}, index {index + 1} is at {following.timestamp}"
    )


def _ensure_sorted_by_ts(edges: Sequence[Edge]) -> list[Edge]:
    """Return ``edges`` in the canonical temporal order — issue #732.

    Sorted by ``(timestamp, src, dst, asset, amount)`` and not by timestamp
    alone: operations share timestamps and endpoints, so those attributes are
    included to make the sequence a property of the edges rather than of how
    they arrived.
    """
    return sorted(
        edges,
        key=lambda e: (
            e.timestamp,
            e.src,
            e.dst,
            e.asset,
            e.amount is not None,
            e.amount if e.amount is not None else 0.0,
        ),
    )


@cached_graph_snapshot(ttl_seconds=1800)
def window_snapshot(
    edges: Sequence[Edge],
    start_ts: int,
    end_ts: int,
    presorted: bool = True,
) -> tuple[set[str], list[Edge]]:
    """Return induced subgraph (nodes, edges) within [start_ts, end_ts] inclusive.

    - edges: sequence of Edge
    - start_ts/end_ts: inclusive window bounds (epoch seconds)
    - presorted: if True, assume edges are sorted by timestamp ascending; otherwise we will sort once.
      This is a promise, not a hint — edges that break it are rejected (see Raises)
      rather than silently windowed at the wrong offsets. Pass ``presorted=False``
      if the edges may arrive in any order; the result is then canonicalised by
      ``(timestamp, src, dst)`` so it does not depend on the input order either.

    Raises:
        ValueError: ``start_ts > end_ts``.
        SnapshotOrderingError: ``presorted=True`` and the edges are not in
            non-decreasing timestamp order.

        Efficiency:
            Binary search finds the window boundaries without allocating a separate
            timestamp array; the returned slice costs O(K).
    """
    if start_ts > end_ts:
        raise _invalid_window_bounds_error(start_ts, end_ts)

    # Issue #546 — skip the defensive copy when the caller already handed us
    # a list; `list(edges)` on an already-materialised list still allocates
    # a full second copy, which is pure overhead at graph sizes where memory
    # is the concern in the first place.
    if presorted:
        sorted_edges = edges if isinstance(edges, list) else list(edges)
        # Reject invalid promises before binary search, which requires ordered
        # input to return correct window boundaries.
        validate_temporal_order(sorted_edges, context="edges passed with presorted=True")
    else:
        sorted_edges = _ensure_sorted_by_ts(edges)

    # Left bound: first index with timestamp >= start_ts
    left = bisect.bisect_left(sorted_edges, start_ts, key=lambda edge: edge.timestamp)
    # Right bound: last index with timestamp <= end_ts -> use bisect_right and subtract 1
    right_exclusive = bisect.bisect_right(sorted_edges, end_ts, key=lambda edge: edge.timestamp)

    if left >= right_exclusive:
        return set(), []

    window_edges = sorted_edges[left:right_exclusive]

    nodes: set[str] = set()
    for e in window_edges:
        nodes.add(e.src)
        nodes.add(e.dst)

    return nodes, window_edges


@cached_graph_snapshot(ttl_seconds=1800)
def snapshot_last_n_days(
    edges: Sequence[Edge],
    now_ts: int,
    days: int = 30,
    presorted: bool = True,
) -> tuple[set[str], list[Edge]]:
    """Convenience wrapper to extract last N days window inclusive of now_ts.

    - days: configurable window size in days (>=1)
    - now_ts: anchor timestamp (epoch seconds)

    The window uses inclusive bounds on both sides: [start_ts, now_ts].
    The start bound is therefore computed as now_ts - days*86400 so events that
    land exactly on the cutoff are included.
    Example: days=1 -> [now_ts-86400, now_ts].
    """
    if days <= 0:
        raise _invalid_day_count_error(days)
    seconds = days * 86400
    start_ts = now_ts - seconds
    if start_ts < 0:
        start_ts = 0
    return window_snapshot(edges, start_ts, now_ts, presorted=presorted)


# ---------------------------------------------------------------------------
# DB-backed time-windowed snapshot slicer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnapshotWindow:
    """A discrete time window slice ready for training."""

    index: int  # 0-based window index (t_0, t_1, …, t_now)
    start: datetime
    end: datetime
    edges: list[Edge]
    nodes: set[str]
    build_duration_s: float | None = field(default=None, compare=False)

    def lineage(
        self, *, snapshot_id: str | None = None, seed: int | None = None
    ) -> "SnapshotLineage":
        """Return this window's provenance record — issue #888.

        Args:
            snapshot_id: Optional stable identifier; defaults to a deterministic
                value derived from the source, index and bounds.
            seed: RNG seed used for this run, recorded on the returned
                lineage so a result can be traced back to the seed that
                produced it (#840).

        Returns:
            A :class:`SnapshotLineage` describing this window.
        """
        return snapshot_lineage(self, snapshot_id=snapshot_id, seed=seed)

    def stable_node_ids(self) -> tuple[str, ...]:
        """Canonical node ids, sorted and deduplicated (#1156).

        The window's ``nodes`` set is unordered; this is the deterministic
        sequence to persist or to align a feature matrix against.
        """
        from .node_ids import account_node_ids

        return account_node_ids(self.nodes)

    def node_index(self) -> dict[str, int]:
        """Deterministic ``node id -> row index`` mapping for this window.

        Sorted by node id, so the same node set always produces the same
        mapping regardless of row order or window index.
        """
        from .node_ids import NodeIndex

        return NodeIndex.from_addresses(self.nodes).as_dict()


@dataclass(frozen=True)
class SnapshotLineage:
    """Provenance of one snapshot window — issue #888.

    A complete lineage record lets an audit or debugging tool answer "which
    slice of which table produced this training example?" without loading the
    edge payload.  Every field through ``temporal_order_valid`` is a pure
    function of the window, so rebuilding the same window produces an equal
    lineage record. ``seed`` and ``git_commit`` (#840) are not: they capture
    the *run's* environment (the RNG seed passed by the caller, the code
    revision in the working tree when the run happened), answering "is this
    result reproducible, and from which code" rather than "which rows".

    Attributes:
        snapshot_id: Stable identifier for this window.
        source: Source table the edges were read from.
        window_index: Zero-based position of the window in the build sequence.
        start: Inclusive UTC start bound.
        end: Inclusive UTC end bound.
        edge_count: Number of edges in the payload.
        node_count: Number of distinct nodes in the payload.
        first_timestamp: Epoch seconds of the first edge, or None if empty.
        last_timestamp: Epoch seconds of the last edge, or None if empty.
        order_by: Columns defining the snapshot's total order.
        temporal_order_valid: Whether edges are in non-decreasing time order.
        seed: RNG seed the caller used for this run, or None if not supplied.
        git_commit: Git commit hash of the working tree at run time, or None
            if unavailable (not a git checkout, git not installed, etc.).
    """

    snapshot_id: str
    source: str
    window_index: int
    start: datetime
    end: datetime
    edge_count: int
    node_count: int
    first_timestamp: int | None
    last_timestamp: int | None
    order_by: tuple[str, ...]
    temporal_order_valid: bool
    seed: int | None = None
    git_commit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the lineage record as a JSON-serialisable dict."""
        return {
            "snapshot_id": self.snapshot_id,
            "source": self.source,
            "window_index": self.window_index,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "edge_count": self.edge_count,
            "node_count": self.node_count,
            "first_timestamp": self.first_timestamp,
            "last_timestamp": self.last_timestamp,
            "order_by": list(self.order_by),
            "temporal_order_valid": self.temporal_order_valid,
            "seed": self.seed,
            "git_commit": self.git_commit,
        }


def snapshot_lineage(
    window: SnapshotWindow,
    *,
    snapshot_id: str | None = None,
    source: str = SNAPSHOT_SOURCE,
    seed: int | None = None,
) -> SnapshotLineage:
    """Build a complete lineage record for ``window`` — issue #888.

    Args:
        window: The snapshot window to describe.
        snapshot_id: Optional identifier. When omitted a deterministic id is
            derived from ``source``, the window index and its bounds, so the
            same window always maps to the same id across runs.
        source: Source table name, defaults to :data:`SNAPSHOT_SOURCE`.
        seed: RNG seed used for this run (#840). Recorded as-is on the
            returned lineage; pass the same seed given to
            ``torch.manual_seed``/the training config so results can be
            traced back to the seed that produced them. ``git_commit`` is
            captured automatically via :func:`detect_git_commit`.

    Returns:
        A :class:`SnapshotLineage` with counts, bounds, ordering contract and
        temporal-order validation for the window.  Empty windows are valid and
        report ``first_timestamp``/``last_timestamp`` as ``None``.
    """
    if snapshot_id is None:
        snapshot_id = (
            f"{source}:{window.index}:{window.start.isoformat()}:{window.end.isoformat()}"
        )

    first_timestamp = window.edges[0].timestamp if window.edges else None
    last_timestamp = window.edges[-1].timestamp if window.edges else None

    return SnapshotLineage(
        snapshot_id=snapshot_id,
        source=source,
        window_index=window.index,
        start=window.start,
        end=window.end,
        edge_count=len(window.edges),
        node_count=len(window.nodes),
        first_timestamp=first_timestamp,
        last_timestamp=last_timestamp,
        order_by=SNAPSHOT_ORDER_COLUMNS,
        temporal_order_valid=_first_inversion(window.edges) < 0,
        seed=seed,
        git_commit=detect_git_commit(),
    )


def _parse_window_size(window: str) -> timedelta:
    """Parse a window size string like '7d', '24h', '3600s' into a timedelta.

    Raises:
        ValueError: if the string is empty/malformed or the size is not
            positive. Issue #991 — a zero or negative size made the snapshot
            iterators loop forever (``window_start += step`` never advanced).
    """
    if not isinstance(window, str) or len(window.strip()) < 2:
        raise ValueError(f"Invalid window size {window!r}. Use e.g. '7d', '24h', '3600s'.")
    window = window.strip()
    unit = window[-1].lower()
    try:
        value = int(window[:-1])
    except ValueError:
        raise ValueError(
            f"Invalid window size {window!r}. Use e.g. '7d', '24h', '3600s'."
        ) from None
    if value <= 0:
        raise ValueError(f"Window size must be positive, got {window!r}.")
    if unit == "d":
        return timedelta(days=value)
    if unit == "h":
        return timedelta(hours=value)
    if unit == "s":
        return timedelta(seconds=value)
    raise _unknown_window_unit_error(window, unit)


@dataclass(frozen=True)
class WindowBounds:
    """One window of the snapshot series, with its boundary semantics.

    ``[start, end)`` for every window except the last, whose ``end`` is
    ``t_now`` itself and is included. ``is_final`` is what distinguishes the
    two, so a consumer never has to re-derive it from the timestamps.

    Adjacent non-overlapping windows share an endpoint: window N's ``end`` is
    window N+1's ``start``, and a row at exactly that instant belongs to
    window N+1 only (see :func:`_end_bound_filter`). Rolling windows
    (``step < window``) deliberately overlap.
    """

    index: int
    start: datetime
    end: datetime
    is_final: bool

    def contains(self, moment: datetime) -> bool:
        """Whether ``moment`` falls inside this window's bounds."""
        if moment < self.start:
            return False
        return moment <= self.end if self.is_final else moment < self.end


def iter_window_bounds(
    t0: datetime,
    t_now: datetime,
    window: str,
    step: str | None = None,
) -> Iterator[WindowBounds]:
    """Yield the window bounds of a snapshot series, in order.

    This is the single definition every DB-backed builder uses:

    * the first window starts at ``t0``;
    * each window is ``[start, end)``, except the last, which ends at
      ``t_now`` and includes it;
    * the final window may be shorter than ``window`` -- it is clamped to
      ``t_now``, never padded;
    * ``step`` defaults to ``window`` (non-overlapping tiling); a smaller
      step produces rolling, overlapping windows;
    * a zero-width range (``t0 == t_now``) has no windows, and
      ``t0 > t_now`` is rejected rather than silently yielding nothing.

    Args:
        t0: Start of the first window.
        t_now: End of the last window.
        window: Window size, e.g. ``'7d'``, ``'24h'``, ``'3600s'``.
        step: Slide step; defaults to ``window``.

    Yields:
        :class:`WindowBounds` with increasing ``index``.

    Raises:
        SnapshotWindowError: ``t0 > t_now``.
        ValueError: ``window`` or ``step`` is malformed or not positive.
    """
    win_delta = _parse_window_size(window)
    step_delta = _parse_window_size(step) if step else win_delta

    if t0 > t_now:
        raise _invalid_datetime_window_bounds_error(t0, t_now)

    start = t0
    index = 0
    while start < t_now:
        end = min(start + win_delta, t_now)
        yield WindowBounds(index=index, start=start, end=end, is_final=end >= t_now)
def _iter_window_slices(
    t0: datetime,
    t_now: datetime,
    win_delta: timedelta,
    step_delta: timedelta,
) -> Iterator[tuple[int, datetime, datetime]]:
    """Yield ``(index, start, end)`` for a snapshot series.

    A zero-width range (``t0 == t_now``) is a real, empty window rather than
    no windows at all: it yields exactly one slice whose bounds are equal.
    Callers that index the first window (or persist one row per window) then
    get a valid empty snapshot instead of ``StopIteration`` / an empty list
    they have to special-case. An inverted range still yields nothing.
    """
    if win_delta <= timedelta(0) or step_delta <= timedelta(0):
        raise ValueError("win_delta and step_delta must be positive")

    if t0 == t_now:
        yield 0, t0, t_now
        return

    index = 0
    start = t0
    while start < t_now:
        end = min(start + win_delta, t_now)
        yield index, start, end
        start += step_delta
        index += 1


def _snapshot_ordering() -> tuple:
    """The total order every DB-backed snapshot query sorts by — issue #732.

    ``timestamp`` on its own is not a total order, so ``ORDER BY timestamp``
    lets the database return tied rows in whatever order its plan produced —
    which changes with the plan, the statistics, or the SQLite/Postgres
    version, and made two runs over unchanged data build different sequences
    out of the same window.

    These columns are the blockchain's own ordering of the activity:

    * ``timestamp`` — the closing time of the ledger the operation is in.
    * ``ledger_sequence`` — a ledger closes every operation it contains in the
      same second, so the ledger is what actually separates those ties.
    * ``operation_id`` / ``hop_index`` — order the rows written for a single
      operation (a path payment decomposes into one row per hop).
    * ``id`` — the insertion order, which is all that remains for rows recorded
      before the natural key existed and which therefore have neither of the
      two columns above.

    Returned as a tuple of columns for ``Query.order_by(*_snapshot_ordering())``.
    """
    from astroml.db.schema import NormalizedTransaction

    return (
        NormalizedTransaction.timestamp,
        NormalizedTransaction.ledger_sequence,
        NormalizedTransaction.operation_id,
        NormalizedTransaction.hop_index,
        NormalizedTransaction.id,
    )


def _naive_utc_bound(moment: datetime) -> datetime:
    """Convert a window bound to naive UTC for comparison against the DB column.

    ``normalized_transactions.timestamp`` is a naive ``DateTime`` column —
    every row in it is UTC by convention, but carries no tzinfo. The window
    builders below normalise ``t0``/``t_now`` to tz-*aware* UTC first so that
    ``window_start += step_delta`` arithmetic is unambiguous; binding one of
    those aware datetimes straight into a ``WHERE timestamp >= :bound``
    comparison hands psycopg a tz-aware value, which it converts to the
    client's local timezone before dropping the tzinfo to match the naive
    column. On any host not running with ``TZ=UTC`` that silently shifts
    every window boundary by the host's UTC offset, so a window could read
    the wrong hour's (or day's) rows without raising anything.

    Converting to UTC and stripping tzinfo here, right before the bound is
    used in a query, keeps the aware datetime everywhere else (arithmetic,
    the ``SnapshotWindow``/``SnapshotMeta`` the caller sees) while making the
    bound that actually reaches the database match the column's own naive
    UTC convention regardless of the host's local timezone.
    """
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


def _end_bound_filter(column, window_end: datetime, t_now: datetime):
    """The upper-bound comparison for a DB-backed window query.

    ``window_end = min(window_start + win_delta, t_now)`` makes consecutive
    non-overlapping windows share an endpoint — window N's end equals window
    N+1's start. Comparing both sides with ``<=``/``>=`` (as each did before
    this fix) therefore matched a row landing exactly on that shared instant
    against both windows, double-counting it in whichever edge list, node
    set or training batch two adjacent windows both fed. Rolling windows
    (``step < window``) are *meant* to overlap, so this isn't about ties in
    general — only about the artefact at a boundary that should not overlap.

    Making the upper bound exclusive (``<``) removes that double count, but
    the very last window must stay inclusive of ``t_now`` itself — otherwise
    a row landing exactly on the end of the whole requested range would fall
    into no window at all rather than just the final one.
    """
    if window_end >= t_now:
        return column <= _naive_utc_bound(window_end)
    return column < _naive_utc_bound(window_end)


def validate_snapshot_window(window: SnapshotWindow) -> None:
    """Raise :class:`SnapshotOrderingError` unless a window is time-ordered.

    The DB-backed builders guarantee this by construction; the check exists so
    a caller — or a test — can assert it on a window it was handed, and so the
    ordering a temporal model consumes is stated in one place.

    Raises:
        SnapshotOrderingError: The window's edges move backwards in time.
    """
    validate_temporal_order(window.edges, context=f"snapshot window {window.index}")


@dataclass(frozen=True)
class SnapshotMeta:
    """Window metadata without the edge payload — issue #199.

    Yielded alongside a fresh edge iterator by
    :func:`iter_db_snapshot_edges` so callers can decide how (or whether)
    to buffer the edges, instead of being forced to hold a fully-built
    ``List[Edge]`` in RAM.
    """

    index: int
    start: datetime
    end: datetime


def iter_db_snapshot_edges(
    window: str = "7d",
    t0: datetime | None = None,
    t_now: datetime | None = None,
    step: str | None = None,
    session=None,
    chunk_size: int = DEFAULT_STREAM_CHUNK_SIZE,
) -> Generator[tuple[SnapshotMeta, Iterator[Edge]], None, None]:
    """Streaming variant of :func:`iter_db_snapshots` — issue #199.

    Each yielded ``(meta, edges)`` pair gives the window bounds plus a
    fresh generator that pulls rows from the database in chunks of
    ``chunk_size`` via SQLAlchemy's ``yield_per`` and converts each row
    into an :class:`Edge` lazily. Peak memory per window is bounded by
    ``chunk_size`` (default 5 000 edges ≈ a few MB) regardless of how
    many edges the window actually contains.

    The edge iterator MUST be drained or discarded before advancing to
    the next ``(meta, edges)`` pair — the underlying SQLAlchemy result
    will be reused. The function does not yield a ``nodes`` set; build
    it incrementally if you need one.

    Use this in place of :func:`iter_db_snapshots` whenever a window may
    plausibly contain enough edges to risk OOM on the training machine.

    Window bounds — issue #834:
        Same contract as :func:`iter_db_snapshots`: each window is
        ``[window_start, window_end)`` except the last, whose end is
        ``t_now`` itself and inclusive. See :func:`_end_bound_filter`.

    Ordering — issue #732:
        Each edge iterator yields the window's rows in the blockchain's total
        order (see :func:`_snapshot_ordering`), so the sequence is
        reproducible across runs. Because the iterator is streamed it is not
        validated; a caller that buffers it can check the materialised list
        with :func:`validate_temporal_order`.
    """
    from sqlalchemy import func as sqlfunc
    from sqlalchemy import select

    from astroml.db.schema import NormalizedTransaction

    if session is None:
        from astroml.db.session import get_session

        session = get_session()

    if chunk_size is None or chunk_size <= 0:
        chunk_size = DEFAULT_STREAM_CHUNK_SIZE

    if t_now is None:
        t_now = datetime.now(timezone.utc)

    if t0 is None:
        result = session.execute(select(sqlfunc.min(NormalizedTransaction.timestamp))).scalar()
        if result is None:
            return  # empty DB
        t0 = result if result.tzinfo else result.replace(tzinfo=timezone.utc)

    if t_now.tzinfo is None:
        t_now = t_now.replace(tzinfo=timezone.utc)
    if t0.tzinfo is None:
        t0 = t0.replace(tzinfo=timezone.utc)

    for bounds in iter_window_bounds(t0, t_now, window, step):
        result = session.execute(
            select(
                NormalizedTransaction.sender,
                NormalizedTransaction.receiver,
                NormalizedTransaction.timestamp,
                NormalizedTransaction.asset,
                NormalizedTransaction.amount,
            )
            .where(
                NormalizedTransaction.timestamp >= _naive_utc_bound(bounds.start),
                _end_bound_filter(NormalizedTransaction.timestamp, bounds.end, t_now),
                NormalizedTransaction.receiver.isnot(None),
                NormalizedTransaction.sender != NormalizedTransaction.receiver,
            )
            # Ordered by the total order of the chain, not by timestamp alone,
            # so a window's edge sequence is reproducible — issue #732.
            .order_by(*_snapshot_ordering())
            .execution_options(yield_per=chunk_size, stream_results=True)
        )

        def _edges_iter(_result=result) -> Iterator[Edge]:
            yield from edges_from_payment_rows(iter(_result))

        yield (
            SnapshotMeta(index=bounds.index, start=bounds.start, end=bounds.end),
            _edges_iter(),
        )


def _build_snapshot_window(
    index: int,
    window_start: datetime,
    window_end: datetime,
    chunk_size: int,
    t_now: datetime,
    max_retries: int = DEFAULT_SNAPSHOT_BUILD_MAX_RETRIES,
) -> SnapshotWindow:
    """Build a single snapshot window from the database.

    Retries up to ``max_retries`` times (issue #972) with exponential
    backoff if the query/build fails — e.g. a transient DB connection drop
    during a long-running parallel backfill — so one flaky window doesn't
    abort the whole orchestration run. Each failed attempt is logged with
    its attempt number and error context; once retries are exhausted the
    final exception is re-raised so genuine (non-transient) failures still
    surface to the caller.

    ``t_now`` is the end of the whole requested range (not just this
    window's own end) so :func:`_end_bound_filter` can tell whether this is
    the final window — see issue #834.
    """
    from sqlalchemy import select

    from astroml.db.schema import NormalizedTransaction
    from astroml.db.session import get_session

    if chunk_size is None or chunk_size <= 0:
        # SQLAlchemy rejects yield_per(0); an empty/misconfigured chunk size
        # must not turn an otherwise empty window into a crash.
        chunk_size = DEFAULT_STREAM_CHUNK_SIZE

    build_started = time.perf_counter()
    attempt = 0
    while True:
        attempt += 1
        session = get_session()
        try:
            result = session.execute(
                select(
                    NormalizedTransaction.sender,
                    NormalizedTransaction.receiver,
                    NormalizedTransaction.timestamp,
                    NormalizedTransaction.asset,
                    NormalizedTransaction.amount,
                )
                .where(
                    NormalizedTransaction.timestamp >= _naive_utc_bound(window_start),
                    _end_bound_filter(NormalizedTransaction.timestamp, window_end, t_now),
                    NormalizedTransaction.receiver.isnot(None),
                    NormalizedTransaction.sender != NormalizedTransaction.receiver,
                )
                .order_by(*_snapshot_ordering())
            )

            edges: list[Edge] = []
            nodes: set[str] = set()

            for edge in edges_from_payment_rows(result.yield_per(chunk_size)):
                edges.append(edge)
                nodes.add(edge.src)
                nodes.add(edge.dst)

            # Issue #546 — drop the SQLAlchemy result/cursor buffers before
            # allocating the returned SnapshotWindow so the two aren't briefly
            # alive together at peak.
            del result

            duration = time.perf_counter() - build_started
            window = SnapshotWindow(
                index=index,
                start=window_start,
                end=window_end,
                edges=edges,
                nodes=nodes,
                build_duration_s=duration,
            )
            _log_snapshot_build(index, duration, len(nodes), len(edges))
            return window
        except Exception as exc:
            if attempt > max_retries:
                logger.error(
                    "Snapshot window %d build failed after %d attempt(s), giving up: %s",
                    index,
                    attempt,
                    exc,
                )
                raise
            delay = DEFAULT_SNAPSHOT_BUILD_RETRY_BASE_DELAY * (2 ** (attempt - 1))
            logger.warning(
                "Snapshot window %d build failed (attempt %d/%d): %s; retrying in %.2fs",
                index,
                attempt,
                max_retries + 1,
                exc,
                delay,
            )
            time.sleep(delay)
        finally:
            session.close()


SNAPSHOT_MAX_ATTEMPTS = 3


def _log_snapshot_build(
    index: int, duration_s: float, node_count: int, edge_count: int
) -> None:
    logger.info(
        "graph snapshot built",
        extra={
            "window_index": index,
            "duration_seconds": duration_s,
            "node_count": node_count,
            "edge_count": edge_count,
        },
    )


def _build_snapshot_window_with_retry(
    index: int,
    window_start: datetime,
    window_end: datetime,
    chunk_size: int,
    t_now: datetime,
    max_attempts: int = SNAPSHOT_MAX_ATTEMPTS,
) -> SnapshotWindow:
    """Build a snapshot window, retrying transient failures (issue #979).

    Each failed attempt is logged; the last exception is re-raised once
    ``max_attempts`` is exhausted.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    for attempt in range(1, max_attempts + 1):
        try:
            return _build_snapshot_window(index, window_start, window_end, chunk_size, t_now)
        except Exception:
            logger.warning(
                "snapshot window build failed",
                extra={"window_index": index, "attempt": attempt, "max_attempts": max_attempts},
                exc_info=True,
            )
            if attempt == max_attempts:
                raise
    raise AssertionError("unreachable")


def iter_db_snapshots(
    window: str = "7d",
    t0: datetime | None = None,
    t_now: datetime | None = None,
    step: str | None = None,
    session=None,
    chunk_size: int = 100_000,
    workers: int = 1,
) -> Generator[SnapshotWindow, None, None]:
    """Yield discrete time-windowed graph snapshots from the database.

    Slices ``normalized_transactions`` into non-overlapping (or rolling)
    windows from ``t0`` to ``t_now``, each of size ``window``.

    Window bounds — issue #834:
        Each window is ``[window_start, window_end)``: the start is
        inclusive, the end is exclusive, *except* for the last window, whose
        end is ``t_now`` itself and is inclusive, so a row landing exactly
        on ``t_now`` is still counted. Consecutive non-overlapping windows
        (the default, ``step`` unset) therefore partition ``[t0, t_now]``
        with no row double-counted at a shared boundary — window N's end is
        window N+1's start, and a row at exactly that instant belongs to
        window N+1, not both. Rolling windows (``step`` smaller than
        ``window``) still overlap as intended; only the boundary artefact
        between *adjacent, non-overlapping* windows is affected.

        All comparisons are done in naive UTC to match
        ``normalized_transactions.timestamp``'s own naive-UTC convention —
        binding a tz-aware bound directly against that column let the
        database client's local timezone shift every window by its UTC
        offset (see :func:`_naive_utc_bound`).

    Args:
        window: Window size string, e.g. ``'7d'``, ``'24h'``, ``'3600s'``.
        t0: Start of the first window. Defaults to the earliest timestamp in DB.
        t_now: End of the last window. Defaults to ``datetime.now(UTC)``.
        step: Slide step between windows (defaults to ``window`` for non-overlapping).
              Set smaller than ``window`` for rolling windows.
        session: SQLAlchemy session. If None, one is created via ``get_session()``.
        chunk_size: Number of rows to stream per fetch from the DB. Larger values
            reduce round-trips but increase peak memory; smaller values keep the
            working set bounded for long-window snapshots.
        workers: Number of concurrent window fetch workers. Set to >1 to prefetch
            windows in parallel when using the default session factory.

    Yields:
        :class:`SnapshotWindow` instances in chronological order, each one's
        edges also in chronological (blockchain) order — issue #732. Windows
        are yielded in increasing ``index`` order, and each window is validated
        before it is yielded.
    """
    from sqlalchemy import func as sqlfunc
    from sqlalchemy import select

    from astroml.db.schema import NormalizedTransaction

    session_provided = session is not None
    if session is None:
        from astroml.db.session import get_session

        session = get_session()

    if chunk_size is None or chunk_size <= 0:
        chunk_size = 100_000

    if t_now is None:
        t_now = datetime.now(timezone.utc)

    if t0 is None:
        result = session.execute(select(sqlfunc.min(NormalizedTransaction.timestamp))).scalar()
        if result is None:
            session.close()
            return  # empty DB
        t0 = result if result.tzinfo else result.replace(tzinfo=timezone.utc)

    if t_now.tzinfo is None:
        t_now = t_now.replace(tzinfo=timezone.utc)
    if t0.tzinfo is None:
        t0 = t0.replace(tzinfo=timezone.utc)

    bounds_iter = iter_window_bounds(t0, t_now, window, step)

    if workers > 1 and not session_provided:
        session.close()

        pending_windows: dict[int, SnapshotWindow] = {}
        futures: dict[int, Future[SnapshotWindow]] = {}
        next_index_to_yield = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:
            exhausted = False
            while not exhausted or futures:
                while not exhausted and len(futures) < workers:
                    try:
                        bounds = next(bounds_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    futures[bounds.index] = executor.submit(
                        _build_snapshot_window_with_retry,
                        bounds.index,
                        bounds.start,
                        bounds.end,
                        chunk_size,
                        t_now,
                    )

                if not futures:
                    break

                done, _ = wait(set(futures.values()), return_when=FIRST_COMPLETED)
                for future in done:
                    result_window = future.result()
                    pending_windows[result_window.index] = result_window
                    future_index = next(idx for idx, fut in futures.items() if fut is future)
                    del futures[future_index]

                while next_index_to_yield in pending_windows:
                    yield pending_windows.pop(next_index_to_yield)
                    next_index_to_yield += 1

        return

    for bounds in bounds_iter:
        result = session.execute(
            select(
                NormalizedTransaction.sender,
                NormalizedTransaction.receiver,
                NormalizedTransaction.timestamp,
                NormalizedTransaction.asset,
                NormalizedTransaction.amount,
            ).where(
                NormalizedTransaction.timestamp >= _naive_utc_bound(bounds.start),
                _end_bound_filter(NormalizedTransaction.timestamp, bounds.end, t_now),
                NormalizedTransaction.receiver.isnot(None),
                NormalizedTransaction.sender != NormalizedTransaction.receiver,
            )
            # Issue #732 — same total order as the streaming and parallel
            # builders, so all three produce the same sequence for a window.
            .order_by(*_snapshot_ordering())
        )

        edges: list[Edge] = []
        nodes: set[str] = set()

        # Stream rows in chunks to keep the working set bounded even for long
        # windows. This avoids pulling the full result set into memory at once.
        for edge in edges_from_payment_rows(result.yield_per(chunk_size)):
            edges.append(edge)
            nodes.add(edge.src)
            nodes.add(edge.dst)

        del result  # Issue #546 — drop cursor buffers before the next window.

        window = SnapshotWindow(
            index=bounds.index,
            start=bounds.start,
            end=bounds.end,
            edges=edges,
            nodes=nodes,
        )
        validate_snapshot_window(window)
        yield window


# ---------------------------------------------------------------------------
# Parallel snapshot construction — issue #768
# ---------------------------------------------------------------------------


def _build_snapshot_window_single(args: tuple) -> SnapshotWindow:
    """Build a single snapshot window — top-level for pickling by joblib."""
    index, window_start, window_end, chunk_size, t_now = args
    return _build_snapshot_window(index, window_start, window_end, chunk_size, t_now)


def parallel_build_snapshots(
    window: str = "7d",
    t0: datetime | None = None,
    t_now: datetime | None = None,
    step: str | None = None,
    chunk_size: int = 100_000,
    n_jobs: int = -1,
    backend: str = "loky",
    batch_size: int | None = None,
) -> list[SnapshotWindow]:
    """Build multiple snapshot windows in parallel using joblib.

    This speeds up snapshot construction for large time ranges by distributing
    independent window builds across CPU cores.  Determinism is preserved:
    results are returned in chronological order regardless of completion time.

    Window bounds — issue #834:
        Same contract as :func:`iter_db_snapshots`: each window is
        ``[window_start, window_end)`` except the last, whose end is
        ``t_now`` itself and inclusive. See :func:`_end_bound_filter`.

    Args:
        window: Window size string, e.g. ``'7d'``, ``'24h'``, ``'3600s'``.
        t0: Start of the first window. Defaults to earliest DB timestamp.
        t_now: End of the last window. Defaults to ``datetime.now(UTC)``.
        step: Slide step between windows (defaults to ``window`` for
            non-overlapping).
        chunk_size: Rows to stream per DB fetch per window.
        n_jobs: Number of parallel workers. ``-1`` uses all CPUs.
        backend: joblib backend (``'loky'`` for processes, ``'threading'``
            for threads).
        batch_size: If set, process windows in batches of this many to
            cap peak memory. ``None`` (default) processes all at once.

    Returns:
        List of :class:`SnapshotWindow` instances in chronological order.
    """
    try:
        from joblib import Parallel, delayed
    except ImportError:
        logger.warning("joblib not installed — falling back to sequential snapshot build")
        return list(
            iter_db_snapshots(
                window=window,
                t0=t0,
                t_now=t_now,
                step=step,
                chunk_size=chunk_size,
                workers=1,
            )
        )

    win_delta = _parse_window_size(window)
    step_delta = _parse_window_size(step) if step else win_delta

    if chunk_size is None or chunk_size <= 0:
        chunk_size = DEFAULT_STREAM_CHUNK_SIZE

    # Resolve time bounds
    from sqlalchemy import func as sqlfunc
    from sqlalchemy import select

    from astroml.db.schema import NormalizedTransaction
    from astroml.db.session import get_session

    session = get_session()
    try:
        if t_now is None:
            t_now = datetime.now(timezone.utc)

        if t0 is None:
            result = session.execute(select(sqlfunc.min(NormalizedTransaction.timestamp))).scalar()
            if result is None:
                return []  # empty DB
            t0 = result if result.tzinfo else result.replace(tzinfo=timezone.utc)

        if t_now.tzinfo is None:
            t_now = t_now.replace(tzinfo=timezone.utc)
        if t0.tzinfo is None:
            t0 = t0.replace(tzinfo=timezone.utc)
    finally:
        session.close()

    # Pre-compute all window arguments from the one boundary definition.
    windows_args: list[tuple[int, datetime, datetime, int, datetime]] = [
        (bounds.index, bounds.start, bounds.end, chunk_size, t_now)
        for bounds in iter_window_bounds(t0, t_now, window, step)
    # Pre-compute all window arguments; a zero-width range is one empty window.
    windows_args: list[tuple[int, datetime, datetime, int, datetime]] = [
        (index, window_start, window_end, chunk_size, t_now)
        for index, window_start, window_end in _iter_window_slices(
            t0, t_now, win_delta, step_delta
        )
    ]

    if not windows_args:
        return []

    logger.info(
        "Parallel snapshot build: %d windows, n_jobs=%d, batch_size=%s",
        len(windows_args),
        n_jobs,
        batch_size or "all",
    )

    # Optionally batch to cap peak memory
    if batch_size and batch_size > 0:
        all_results: list[SnapshotWindow] = []
        for batch_start in range(0, len(windows_args), batch_size):
            batch = windows_args[batch_start : batch_start + batch_size]
            results = Parallel(n_jobs=n_jobs, backend=backend)(
                delayed(_build_snapshot_window_single)(args) for args in batch
            )
            # Sort by index to preserve chronological order
            results.sort(key=lambda sw: sw.index)
            all_results.extend(results)
        return all_results

    results = Parallel(n_jobs=n_jobs, backend=backend)(
        delayed(_build_snapshot_window_single)(args) for args in windows_args
    )
    # Sort by index to preserve chronological order
    results.sort(key=lambda sw: sw.index)
    return results


def compute_node_features_parallel(
    node_ids: Sequence[str],
    compute_fn: Any,
    n_jobs: int = -1,
    backend: str = "loky",
    batch_size: int = 1000,
) -> dict[str, Any]:
    """Compute node features in parallel for independent nodes.

    Each node's feature computation is independent, making this embarrassingly
    parallel.  Determinism is preserved because results are keyed by node ID.

    Args:
        node_ids: Sequence of node identifiers to compute features for.
        compute_fn: Callable ``(node_id) -> features`` that computes features
            for a single node.
        n_jobs: Number of parallel workers. ``-1`` uses all CPUs.
        backend: joblib backend.
        batch_size: Nodes per batch to limit peak memory.

    Returns:
        Dict mapping ``node_id -> computed features``.
    """
    try:
        from joblib import Parallel, delayed
    except ImportError:
        logger.warning("joblib not installed — falling back to sequential")
        return {nid: compute_fn(nid) for nid in node_ids}

    all_results: dict[str, Any] = {}
    node_list = list(node_ids)

    for batch_start in range(0, len(node_list), batch_size):
        batch = node_list[batch_start : batch_start + batch_size]
        features = Parallel(n_jobs=n_jobs, backend=backend)(
            delayed(compute_fn)(nid) for nid in batch
        )
        for nid, feat in zip(batch, features):
            all_results[nid] = feat

    return all_results


# ---------------------------------------------------------------------------
# Resource analysis — issue #984
# ---------------------------------------------------------------------------

# Rough per-object footprint used for capacity planning, not exact accounting.
EDGE_BYTES_ESTIMATE = 200
NODE_BYTES_ESTIMATE = 100


@dataclass(frozen=True)
class SnapshotResourceReport:
    """Aggregate resource usage across a set of snapshot windows."""

    window_count: int
    total_edges: int
    total_nodes: int
    max_edges: int
    max_nodes: int
    peak_window_index: int | None
    estimated_peak_bytes: int


def analyze_snapshot_resources(windows: Sequence[SnapshotWindow]) -> SnapshotResourceReport:
    """Summarise edge/node counts and estimated peak memory for ``windows``.

    Args:
        windows: Snapshot windows to analyse (may be empty).

    Returns:
        A :class:`SnapshotResourceReport`. ``peak_window_index`` is the
        ``index`` of the window with the largest estimated footprint, or
        ``None`` when ``windows`` is empty.
    """
    total_edges = total_nodes = max_edges = max_nodes = peak_bytes = 0
    peak_index: int | None = None
    for w in windows:
        n_edges, n_nodes = len(w.edges), len(w.nodes)
        total_edges += n_edges
        total_nodes += n_nodes
        max_edges = max(max_edges, n_edges)
        max_nodes = max(max_nodes, n_nodes)
        size = n_edges * EDGE_BYTES_ESTIMATE + n_nodes * NODE_BYTES_ESTIMATE
        if peak_index is None or size > peak_bytes:
            peak_bytes, peak_index = size, w.index

    report = SnapshotResourceReport(
        window_count=len(windows),
        total_edges=total_edges,
        total_nodes=total_nodes,
        max_edges=max_edges,
        max_nodes=max_nodes,
        peak_window_index=peak_index,
        estimated_peak_bytes=peak_bytes,
    )
    logger.debug("snapshot resource report", extra={"report": report})
    return report
