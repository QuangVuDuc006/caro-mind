"""Immutable, versioned records for completed CaroMind matches."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from math import isfinite
from typing import ClassVar, cast
from uuid import UUID, uuid4

from game.errors import GameError
from game.game_state import GameResult, GameState
from game.move import Move


Coordinate = tuple[int, int]


class PlayerKind(str, Enum):
    """Supported player categories in the stable match schema."""

    HUMAN = "human"
    AI = "ai"


@dataclass(frozen=True, slots=True)
class PlayerDescriptor:
    """A stable description of one side of a recorded match."""

    kind: PlayerKind | str
    name: str
    agent_name: str | None = None

    def __post_init__(self) -> None:
        try:
            kind = PlayerKind(self.kind)
        except (TypeError, ValueError) as error:
            choices = ", ".join(kind.value for kind in PlayerKind)
            raise ValueError(f"kind must be one of: {choices}") from error
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.agent_name is not None and type(self.agent_name) is not str:
            raise ValueError("agent_name must be a string or None")
        object.__setattr__(self, "kind", kind)

    def to_dict(self) -> dict[str, str | None]:
        """Return the JSON-compatible representation used by match records."""
        return {
            "kind": cast(PlayerKind, self.kind).value,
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
            or self.board_size < 5
        ):
            raise ValueError("board_size must be an integer of at least 5")
        if not isinstance(self.player_x, PlayerDescriptor):
            raise ValueError("player_x must be a PlayerDescriptor")
        if not isinstance(self.player_o, PlayerDescriptor):
            raise ValueError("player_o must be a PlayerDescriptor")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")

        result = self.result.value if isinstance(self.result, Enum) else self.result
        try:
            normalized_result = GameResult(result)
        except (TypeError, ValueError) as error:
            raise ValueError("result must be a known GameResult value") from error
        if normalized_result is GameResult.IN_PROGRESS:
            raise ValueError("result must be terminal")

        if not isinstance(self.game_id, (str, UUID)):
            raise ValueError("game_id must be a valid UUID")
        try:
            game_id = str(UUID(str(self.game_id)))
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("game_id must be a valid UUID") from error

        object.__setattr__(self, "game_id", game_id)
        object.__setattr__(self, "completed_at", self.completed_at.astimezone(UTC))
        object.__setattr__(self, "result", normalized_result.value)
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
        moves = _replay_moves(self.moves, self.board_size, normalized_result)
        object.__setattr__(self, "moves", moves)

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
            "moves": [
                [row, column]
                for row, column in cast(tuple[Coordinate, ...], self.moves)
            ],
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
    if not (0 <= row < board_size and 0 <= column < board_size):
        raise ValueError("move coordinates must be within board_size")
    return row, column


def _replay_moves(
    moves: tuple[Coordinate | Move, ...],
    board_size: int,
    expected_result: GameResult,
) -> tuple[Coordinate, ...]:
    normalized, state = _replay_history(moves, board_size)
    if state.result is not expected_result:
        raise ValueError(
            f"result {expected_result.value!r} does not match replay result "
            f"{state.result.value!r}"
        )
    return normalized


def _replay_history(
    moves: tuple[Coordinate | Move, ...],
    board_size: int,
) -> tuple[tuple[Coordinate, ...], GameState]:
    state = GameState(size=board_size)
    normalized: list[Coordinate] = []
    try:
        indexed_moves = enumerate(moves)
    except TypeError as error:
        raise ValueError("moves must be an iterable of legal coordinates") from error

    for index, move in indexed_moves:
        if state.result is not GameResult.IN_PROGRESS:
            raise ValueError("move history cannot continue after a terminal state")
        if isinstance(move, Move) and move.player != state.current_player:
            raise ValueError(
                f"move history has invalid player alternation at index {index}"
            )

        coordinate = _normalize_move(move, board_size)
        try:
            state.make_move(*coordinate)
        except GameError as error:
            raise ValueError(
                f"invalid move history at index {index}: {error}"
            ) from error
        normalized.append(coordinate)
    return tuple(normalized), state


__all__ = ["Coordinate", "MatchRecord", "PlayerDescriptor", "PlayerKind"]
