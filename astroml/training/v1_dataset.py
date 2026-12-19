"""Canonical v1 dataset object for reproducible, leakage-safe graph datasets.

This wraps the existing temporal split primitives (:mod:`astroml.training.temporal_split`)
behind a single, versioned object so every v1 pipeline consumer builds and describes
datasets the same way, instead of each caller re-deriving train/test edges and
bookkeeping metadata by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from astroml.training.temporal_split import GraphSplitResult, temporal_graph_split

DATASET_SCHEMA_VERSION = "v1"


@dataclass(frozen=True)
class V1Dataset:
    """A canonical, versioned snapshot of a temporally-split graph dataset.

    Attributes:
        name: Human-readable identifier for this dataset (e.g. a pipeline run id).
        train_edges: Edges assigned to the training split.
        test_edges: Edges assigned to the test split.
        cutoff: The timestamp (or ratio-derived boundary) used to separate the splits.
        schema_version: Dataset schema version; always ``"v1"`` for this object.
        metadata: Free-form, caller-supplied provenance (source, split params, etc.).
    """

    name: str
    train_edges: List[Any]
    test_edges: List[Any]
    cutoff: Any
    schema_version: str = DATASET_SCHEMA_VERSION
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_split_result(
        cls,
        name: str,
        split_result: GraphSplitResult,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "V1Dataset":
        """Build a V1Dataset from an existing :class:`GraphSplitResult`."""
        return cls(
            name=name,
            train_edges=list(split_result.train_edges),
            test_edges=list(split_result.test_edges),
            cutoff=split_result.cutoff,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_edges(
        cls,
        name: str,
        edges: Sequence[Any],
        *,
        train_ratio: float = 0.8,
        cutoff: Any = None,
        time_attr: str = "timestamp",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "V1Dataset":
        """Build a V1Dataset directly from raw edges using the standard temporal split.

        Delegates to :func:`astroml.training.temporal_split.temporal_graph_split` so the
        leakage-safety guarantees (strict past-trains-on-future ordering) are identical
        to every other v1 consumer. ``train_ratio`` is ignored when ``cutoff`` is given,
        mirroring the underlying function's behavior.
        """
        result = temporal_graph_split(
            edges, train_ratio=train_ratio, cutoff=cutoff, time_attr=time_attr
        )
        return cls.from_split_result(name, result, metadata=metadata)

    def describe(self) -> Dict[str, Any]:
        """Return a small, serializable summary useful for logging/reproducibility."""
        return {
            "name": self.name,
            "schema_version": self.schema_version,
            "train_size": len(self.train_edges),
            "test_size": len(self.test_edges),
            "cutoff": self.cutoff,
            "metadata": dict(self.metadata),
        }

    def is_empty(self) -> bool:
        """True if either split has no edges."""
        return len(self.train_edges) == 0 or len(self.test_edges) == 0
