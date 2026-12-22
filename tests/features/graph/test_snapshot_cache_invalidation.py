"""Cache invalidation for graph snapshot functions (issue #912)."""

from __future__ import annotations

from fnmatch import fnmatch
from unittest.mock import MagicMock, patch


def test_invalidating_graph_snapshot_cache_recomputes_window(graph_snapshot_module) -> None:
    """A changed same-size edge list must be visible after prefix invalidation."""
    from astroml.cache.redis_cache import CacheKeyPrefix, RedisCache, invalidate_cache

    previous_instance = RedisCache._instance
    RedisCache._instance = None
    try:
        storage: dict[str, bytes] = {}
        client = MagicMock()
        client.get.side_effect = lambda key: storage.get(key)
        client.set.side_effect = lambda key, value: storage.__setitem__(key, value)
        client.setex.side_effect = lambda key, _ttl, value: storage.__setitem__(key, value)
        client.delete.side_effect = lambda *keys: sum(
            1 for key in keys if storage.pop(key, None) is not None
        )
        client.keys.side_effect = lambda pattern: [
            key for key in storage if fnmatch(key, pattern)
        ]

        with patch.object(RedisCache, "_connect"):
            cache = RedisCache()
            cache._client = client

            edges = [graph_snapshot_module.Edge(src="a", dst="b", timestamp=10)]
            _, first = graph_snapshot_module.window_snapshot(edges, 0, 20)
            assert [(edge.src, edge.dst) for edge in first] == [("a", "b")]

            edges[0] = graph_snapshot_module.Edge(src="a", dst="c", timestamp=10)
            _, still_cached = graph_snapshot_module.window_snapshot(edges, 0, 20)
            assert [(edge.src, edge.dst) for edge in still_cached] == [("a", "b")]

            assert invalidate_cache(CacheKeyPrefix.GRAPH_SNAPSHOT) == 1

            nodes, refreshed = graph_snapshot_module.window_snapshot(edges, 0, 20)
            assert nodes == {"a", "c"}
            assert [(edge.src, edge.dst) for edge in refreshed] == [("a", "c")]
    finally:
        RedisCache._instance = previous_instance
