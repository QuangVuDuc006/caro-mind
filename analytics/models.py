"""Immutable, versioned records for completed CaroMind matches."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from math import isfinite
from typing import ClassVar
from uuid import UUID, uuid4

from game.game_state import GameResult
from game.move import Move


Coordinate = tuple[int, int]


@dataclass(frozen=True, slots=True)
class PlayerDescriptor:
    """A stable description of one side of a recorded match."""

    kind: str
    name: str
    agent_name: str | None = None

    def __post_init__(self) -> None:
        if type(self.kind) is not str or not self.kind.strip():
            raise ValueError("kind must be a non-empty string")
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.agent_name is not None and type(self.agent_name) is not str:
            raise ValueError("agent_name must be a string or None")

    def to_dict(self) -> dict[str, str | None]:
        """Return the JSON-compatible representation used by match records."""
        return {
            "kind": self.kind,
            "name": self.name,
            "agent_name": self.agent_name,
        }


@dataclass(frozen=True, slots=True)
class MatchRecord:
    """A complete match encoded in the stable version-one analytics schema."""

    schema_version: ClassVar[int] = 1

    board_size: int
    player_x: PlayerDescriptor
    player_o: PlayerDescriptor
    result: str | GameResult
    game_id: str | UUID = field(default_factory=lambda: str(uuid4()))
    completed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    seed: int | None = None
    moves: tuple[Coordinate | Move, ...] = ()
    duration_seconds: float = 0.0
    ai_nodes: int = 0
    ai_think_seconds: float = 0.0
    ai_max_depth: int = 0

    def __post_init__(self) -> None:
        if self.completed_at.tzinfo is None or self.completed_at.utcoffset() is None:
            raise ValueError("completed_at must be timezone-aware")
        if (
            isinstance(self.board_size, bool)
            or not isinstance(self.board_size, int)
            or self.board_size < 1
        ):
            raise ValueError("board_size must be a positive integer")
        if not isinstance(self.player_x, PlayerDescriptor):
            raise ValueError("player_x must be a PlayerDescriptor")
        if not isinstance(self.player_o, PlayerDescriptor):
            raise ValueError("player_o must be a PlayerDescriptor")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")

        result = self.result
        if isinstance(result, Enum):
            if not isinstance(result.value, str):
                raise ValueError("result enum values must be strings")
            result = result.value
        if not isinstance(result, str):
            raise ValueError("result must be a string or string-valued enum")

        object.__setattr__(self, "game_id", str(self.game_id))
        object.__setattr__(self, "completed_at", self.completed_at.astimezone(UTC))
        object.__setattr__(self, "result", result)
        object.__setattr__(
            self,
            "duration_seconds",
            _nonnegative_finite_number("duration_seconds", self.duration_seconds),
        )
        object.__setattr__(
            self,
            "ai_think_seconds",
            _nonnegative_finite_number("ai_think_seconds", self.ai_think_seconds),
        )
        object.__setattr__(
            self, "ai_nodes", _nonnegative_integer("ai_nodes", self.ai_nodes)
        )
        object.__setattr__(
            self,
            "ai_max_depth",
            _nonnegative_integer("ai_max_depth", self.ai_max_depth),
        )
        object.__setattr__(
            self,
            "moves",
            tuple(_normalize_move(move, self.board_size) for move in self.moves),
        )

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-compatible values for the version-one schema."""
        return {
            "schema_version": self.schema_version,
            "game_id": self.game_id,
            "completed_at": self.completed_at.isoformat(),
            "board_size": self.board_size,
            "seed": self.seed,
            "player_x": self.player_x.to_dict(),
            "player_o": self.player_o.to_dict(),
            "result": self.result,
            "moves": [[row, column] for row, column in self.moves],
            "duration_seconds": self.duration_seconds,
            "ai_nodes": self.ai_nodes,
            "ai_think_seconds": self.ai_think_seconds,
            "ai_max_depth": self.ai_max_depth,
        }


def _nonnegative_finite_number(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _nonnegative_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _normalize_move(move: Coordinate | Move, board_size: int) -> Coordinate:
    if isinstance(move, Move):
        row, column = move.row, move.col
    elif isinstance(move, tuple) and len(move) == 2:
        row, column = move
    else:
        raise ValueError("moves must contain Move objects or coordinate tuples")

    if (
        isinstance(row, bool)
        or not isinstance(row, int)
        or isinstance(column, bool)
        or not isinstance(column, int)
    ):
        raise ValueError("move coordinates must be integers")
    if not (
        0 <= row < board_size and 0 <= column < board_size
    ):
        raise ValueError("move coordinates must be within board_size")
    return row, column


__all__ = ["Coordinate", "MatchRecord", "PlayerDescriptor"]
