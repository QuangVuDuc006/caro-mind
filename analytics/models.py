"""Immutable, versioned records for completed CaroMind matches."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import ClassVar
from uuid import UUID, uuid4


Coordinate = tuple[int, int]


@dataclass(frozen=True, slots=True)
class PlayerDescriptor:
    """A stable description of one side of a recorded match."""

    kind: str
    name: str
    agent_name: str | None = None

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
    result: str | Enum
    game_id: str | UUID = field(default_factory=lambda: str(uuid4()))
    completed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    seed: int | None = None
    moves: tuple[Coordinate, ...] = ()
    duration_seconds: float = 0.0
    ai_nodes: int = 0
    ai_think_seconds: float = 0.0
    ai_max_depth: int = 0

    def __post_init__(self) -> None:
        if self.completed_at.tzinfo is None or self.completed_at.utcoffset() is None:
            raise ValueError("completed_at must be timezone-aware")

        object.__setattr__(self, "game_id", str(self.game_id))
        object.__setattr__(self, "completed_at", self.completed_at.astimezone(UTC))
        object.__setattr__(
            self,
            "moves",
            tuple((int(row), int(column)) for row, column in self.moves),
        )

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-compatible values for the version-one schema."""
        result = self.result.value if isinstance(self.result, Enum) else self.result
        return {
            "schema_version": self.schema_version,
            "game_id": self.game_id,
            "completed_at": self.completed_at.isoformat(),
            "board_size": self.board_size,
            "seed": self.seed,
            "player_x": self.player_x.to_dict(),
            "player_o": self.player_o.to_dict(),
            "result": result,
            "moves": [[row, column] for row, column in self.moves],
            "duration_seconds": self.duration_seconds,
            "ai_nodes": self.ai_nodes,
            "ai_think_seconds": self.ai_think_seconds,
            "ai_max_depth": self.ai_max_depth,
        }


__all__ = ["Coordinate", "MatchRecord", "PlayerDescriptor"]
