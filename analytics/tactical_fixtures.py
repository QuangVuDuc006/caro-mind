"""Versioned deterministic tactical positions for AI release gates."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.errors import GameError
from game.game_state import GameMode, GameResult, GameState

Move = tuple[int, int]


@dataclass(frozen=True, slots=True)
class TacticalFixture:
    """One immutable legal position and its accepted tactical continuations."""

    schema_version: ClassVar[int] = 1

    name: str
    scenario_tag: str
    reason: str
    size: int
    seed: int
    informational_time_limit_seconds: float
    moves: tuple[Move, ...]
    side_to_move: int
    accepted_moves: frozenset[Move]
    medium_gate: bool

    def __post_init__(self) -> None:
        for field_name in ("name", "scenario_tag", "reason"):
            value = getattr(self, field_name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if (
            isinstance(self.size, bool)
            or not isinstance(self.size, int)
            or self.size < 5
        ):
            raise ValueError("size must be an integer of at least 5")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.side_to_move not in (PLAYER_X, PLAYER_O) or isinstance(
            self.side_to_move, bool
        ):
            raise ValueError("side_to_move must be PLAYER_X or PLAYER_O")
        if not isinstance(self.medium_gate, bool):
            raise ValueError("medium_gate must be a boolean")
        limit = self.informational_time_limit_seconds
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not isfinite(limit)
            or limit <= 0
        ):
            raise ValueError("informational_time_limit_seconds must be positive")

        moves = tuple(_normalize_move(move, self.size, "moves") for move in self.moves)
        accepted = frozenset(
            _normalize_move(move, self.size, "accepted_moves")
            for move in self.accepted_moves
        )
        if not accepted:
            raise ValueError("accepted_moves must be non-empty")
        object.__setattr__(self, "moves", moves)
        object.__setattr__(self, "accepted_moves", accepted)
        object.__setattr__(self, "informational_time_limit_seconds", float(limit))

        state = self.create_state()
        for row, column in accepted:
            if state.board.cells[row][column] != EMPTY:
                raise ValueError("accepted_moves must name empty cells")

    def create_state(self) -> GameState:
        """Replay the fixture through the public game API and return its state."""
        state = GameState(size=self.size, mode=GameMode.AI_VS_AI)
        for index, move in enumerate(self.moves):
            if state.result is not GameResult.IN_PROGRESS:
                raise ValueError(f"move history becomes terminal before index {index}")
            try:
                state.make_move(*move)
            except GameError as error:
                raise ValueError(
                    f"invalid move history at index {index}: {error}"
                ) from error
        if state.result is not GameResult.IN_PROGRESS:
            raise ValueError("fixture move history must remain nonterminal")
        if state.current_player != self.side_to_move:
            raise ValueError("side_to_move does not match replay")
        return state

    def to_dict(self) -> dict[str, object]:
        """Return the stable JSON-native fixture schema."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "scenario_tag": self.scenario_tag,
            "reason": self.reason,
            "size": self.size,
            "seed": self.seed,
            "informational_time_limit_seconds": self.informational_time_limit_seconds,
            "moves": [list(move) for move in self.moves],
            "side_to_move": self.side_to_move,
            "accepted_moves": [list(move) for move in sorted(self.accepted_moves)],
            "medium_gate": self.medium_gate,
        }


def _normalize_move(move: object, size: int, field_name: str) -> Move:
    if not isinstance(move, tuple) or len(move) != 2:
        raise ValueError(f"{field_name} must contain coordinate tuples")
    row, column = move
    if (
        isinstance(row, bool)
        or not isinstance(row, int)
        or isinstance(column, bool)
        or not isinstance(column, int)
    ):
        raise ValueError(f"{field_name} coordinates must be integers")
    if not (0 <= row < size and 0 <= column < size):
        raise ValueError(f"{field_name} coordinates must be in bounds")
    return row, column


def tactical_fixtures() -> tuple[TacticalFixture, ...]:
    """Return the complete deterministic v1 tactical release corpus."""
    shared = {
        "size": 9,
        "side_to_move": PLAYER_X,
        "informational_time_limit_seconds": 2.0,
        "medium_gate": True,
    }
    return (
        TacticalFixture(
            name="horizontal_win_in_one",
            scenario_tag="win_in_one",
            reason="Take either open end of a horizontal four to win immediately.",
            seed=20260801,
            moves=((4, 2), (0, 0), (4, 3), (0, 2), (4, 4), (1, 0), (4, 5), (1, 2)),
            accepted_moves=frozenset({(4, 1), (4, 6)}),
            **shared,
        ),
        TacticalFixture(
            name="block_edge_four",
            scenario_tag="block_win_in_one",
            reason="Block the only open end of O's edge-anchored four.",
            seed=20260802,
            moves=((0, 5), (4, 0), (1, 7), (4, 1), (2, 5), (4, 2), (2, 7), (4, 3)),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="cross_axis_win_in_two",
            scenario_tag="win_in_two",
            reason="Create intersecting four threats that force a win on the following turn.",
            seed=20260803,
            moves=(
                (3, 3),
                (0, 0),
                (3, 4),
                (0, 2),
                (3, 6),
                (1, 0),
                (2, 5),
                (1, 2),
                (4, 5),
                (2, 0),
                (5, 5),
                (2, 2),
            ),
            accepted_moves=frozenset({(3, 5)}),
            **(shared | {"medium_gate": False}),
        ),
        TacticalFixture(
            name="extend_open_three",
            scenario_tag="open_four",
            reason="Extend the open horizontal three from either end while retaining two winning ends.",
            seed=20260804,
            moves=((4, 3), (0, 0), (4, 4), (0, 2), (4, 5), (1, 0)),
            accepted_moves=frozenset({(4, 2), (4, 6)}),
            **shared,
        ),
        TacticalFixture(
            name="orthogonal_double_three",
            scenario_tag="double_three",
            reason="Occupy the center to form simultaneous open horizontal and vertical threes.",
            seed=20260805,
            moves=((4, 3), (0, 0), (4, 5), (0, 2), (3, 4), (1, 0), (5, 4), (1, 2)),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="orthogonal_double_threat",
            scenario_tag="double_threat",
            reason="Occupy the center to create independent horizontal and vertical winning threats.",
            seed=20260806,
            moves=(
                (4, 2),
                (0, 0),
                (4, 3),
                (0, 2),
                (4, 5),
                (1, 0),
                (2, 4),
                (1, 2),
                (3, 4),
                (2, 0),
                (5, 4),
                (2, 2),
            ),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="forced_vertical_edge_defense",
            scenario_tag="forced_defense",
            reason="Defend the sole winning endpoint of O's vertical edge four.",
            seed=20260807,
            moves=((0, 0), (0, 8), (0, 2), (1, 8), (1, 0), (2, 8), (1, 2), (3, 8)),
            accepted_moves=frozenset({(4, 8)}),
            **shared,
        ),
        TacticalFixture(
            name="edge_diagonal_finish",
            scenario_tag="edge_board_tactic",
            reason="Complete the diagonal that begins in the top-left corner.",
            seed=20260808,
            moves=((0, 0), (8, 0), (1, 1), (8, 2), (2, 2), (7, 0), (3, 3), (7, 2)),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="ignore_greedy_attack_and_block",
            scenario_tag="greedy_move_trap",
            reason="Ignore X's attractive open-three extension and block O's immediate edge win.",
            seed=20260809,
            moves=((6, 2), (4, 0), (6, 3), (4, 1), (6, 4), (4, 2), (0, 0), (4, 3)),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="block_opposite_edge_four",
            scenario_tag="block_win_in_one_opposite",
            reason="Block the left endpoint of O's right-edge horizontal four.",
            seed=20260810,
            moves=((0, 0), (4, 5), (0, 2), (4, 6), (1, 0), (4, 7), (1, 2), (4, 8)),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="diagonal_horizontal_fork_creation",
            scenario_tag="fork_creation",
            reason="Create independent horizontal and diagonal four threats at their intersection.",
            seed=20260811,
            moves=(
                (5, 3),
                (0, 0),
                (5, 4),
                (0, 2),
                (5, 6),
                (1, 0),
                (3, 3),
                (1, 2),
                (4, 4),
                (8, 0),
                (6, 6),
                (8, 2),
            ),
            accepted_moves=frozenset({(5, 5)}),
            **shared,
        ),
        TacticalFixture(
            name="prevent_orthogonal_fork",
            scenario_tag="fork_prevention",
            reason="Occupy the intersection before O can create a double-four fork.",
            seed=20260812,
            moves=(
                (0, 0),
                (4, 2),
                (0, 2),
                (4, 3),
                (1, 0),
                (4, 5),
                (1, 2),
                (2, 4),
                (7, 0),
                (3, 4),
                (7, 2),
                (5, 4),
            ),
            accepted_moves=frozenset({(4, 4)}),
            **shared,
        ),
        TacticalFixture(
            name="delay_forced_double_four_loss",
            scenario_tag="forced_loss_delay",
            reason="Block O's immediate edge win before O creates an unavoidable double-four fork.",
            seed=20260813,
            moves=(
                (8, 0),
                (0, 0),
                (8, 2),
                (0, 1),
                (8, 4),
                (0, 2),
                (8, 6),
                (0, 3),
                (7, 1),
                (4, 2),
                (7, 3),
                (4, 3),
                (7, 5),
                (4, 5),
                (6, 0),
                (2, 4),
                (6, 2),
                (3, 4),
                (6, 6),
                (5, 4),
            ),
            accepted_moves=frozenset({(0, 4)}),
            **shared,
        ),
    )


__all__ = ["Move", "TacticalFixture", "tactical_fixtures"]
