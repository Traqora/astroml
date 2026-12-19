"""Stable node identifiers for account addresses (#1156).

A graph node's identity must be a property of the account, not of the window,
the row order or the process that happened to see it first. Two runs over the
same address therefore produce the same id, and two spellings of the same
address (for example with surrounding whitespace from a CSV import) do not
silently become two nodes.

The identifier is the canonical address string itself:

* surrounding whitespace is removed;
* embedded whitespace and NUL bytes are rejected -- an address containing
  them is malformed, not a different account;
* case is preserved. Stellar StrKey addresses are base32 and case-sensitive,
  so upper-casing would merge distinct accounts;
* no window, index or timestamp participates.

:class:`NodeIndex` adds the deterministic address -> integer mapping used when
an edge list has to become an ``edge_index``. Its order is sorted, so the same
address set always produces the same mapping. The *ids* are stable across
snapshots; the integer indices are stable only for a given node set, which is
exactly what a model's embedding matrix is built from.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


def account_node_id(address: str) -> str:
    """Return the stable node id for a Stellar account address.

    Args:
        address: Raw account address, e.g. from a database row or CSV.

    Returns:
        The canonical address string.

    Raises:
        TypeError: ``address`` is not a string.
        ValueError: ``address`` is empty, whitespace-only, or contains
            embedded whitespace or a NUL byte.
    """
    if not isinstance(address, str):
        raise TypeError(f"account address must be a string, got {type(address).__name__}")
    canonical = address.strip()
    if not canonical:
        raise ValueError("account address must not be empty")
    if "\x00" in canonical or any(ch.isspace() for ch in canonical):
        raise ValueError(f"account address contains whitespace or NUL: {address!r}")
    return canonical


def account_node_ids(addresses: Iterable[str]) -> tuple[str, ...]:
    """Canonical ids for ``addresses``, deduplicated and sorted.

    Sorting is what makes the result independent of input order, so the same
    set of accounts always yields the same tuple -- across shards, windows and
    machines.
    """
    return tuple(sorted({account_node_id(address) for address in addresses}))


@dataclass(frozen=True)
class NodeIndex:
    """A deterministic bijection between node ids and contiguous integers.

    ``nodes`` is sorted and unique, so ``index_of`` depends only on the node
    set. Construct through :meth:`from_addresses` unless the ids are already
    canonical and ordered.
    """

    nodes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.nodes != tuple(sorted(set(self.nodes))):
            raise ValueError("NodeIndex nodes must be unique and sorted")

    @classmethod
    def from_addresses(cls, addresses: Iterable[str]) -> NodeIndex:
        """Build the index from raw addresses in any order."""
        return cls(account_node_ids(addresses))

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, node: object) -> bool:
        return node in self.nodes

    def index_of(self, address: str) -> int:
        """Integer index of ``address``.

        Raises:
            KeyError: the address is not part of this index.
        """
        try:
            return self.nodes.index(account_node_id(address))
        except ValueError:
            raise KeyError(f"node {address!r} is not in this index") from None

    def node_at(self, index: int) -> str:
        """Id at ``index`` (raises ``IndexError`` outside the range)."""
        return self.nodes[index]

    def as_dict(self) -> dict[str, int]:
        """The mapping as a plain ``dict``, in index order."""
        return {node: index for index, node in enumerate(self.nodes)}


__all__ = [
    "NodeIndex",
    "account_node_id",
    "account_node_ids",
]
