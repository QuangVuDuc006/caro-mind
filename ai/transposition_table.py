"""Deterministic, depth-aware storage for completed search results."""

from dataclasses import dataclass
from enum import Enum
from typing import Hashable

Move = tuple[int, int]


class BoundType(str, Enum):
    """How a cached score relates to the node's exact minimax value."""

    EXACT = "exact"
    LOWER = "lower"
    UPPER = "upper"


@dataclass(frozen=True, slots=True)
class TranspositionEntry:
    depth: int
    score: float
    bound: BoundType
    best_move: Move | None


class TranspositionTable:
    """A bounded FIFO table that prefers results from deeper searches."""

    def __init__(self, max_entries: int) -> None:
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries < 1
        ):
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._entries: dict[Hashable, TranspositionEntry] = {}

    def get(self, key: Hashable) -> TranspositionEntry | None:
        return self._entries.get(key)

    def store(self, key: Hashable, entry: TranspositionEntry) -> None:
        existing = self._entries.get(key)
        if existing is not None and entry.depth < existing.depth:
            return
        if existing is not None:
            del self._entries[key]
        self._entries[key] = entry
        if len(self._entries) > self.max_entries:
            del self._entries[next(iter(self._entries))]

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


__all__ = ["BoundType", "TranspositionEntry", "TranspositionTable"]
