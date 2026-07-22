"""Seeded, alternating-side AI tournaments with machine-readable results."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import ClassVar, Sequence, cast

from ai import BaseAgent
from ai.factory import AGENT_SPECS, create_agent
from ai.models import AIDecision
from analytics.models import (
    Coordinate,
    MatchRecord,
    PlayerDescriptor,
    _nonnegative_finite_number,
    _nonnegative_integer,
    _replay_history,
)
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.game_state import GameMode, GameResult, GameState
from game.move import Move

_GAME_SEED_STEP = 1009


class IllegalAgentMoveError(ValueError):
    """Raised when an agent does not return one currently legal coordinate."""


class EvaluationTermination(str, Enum):
    """Why an evaluation game stopped."""

    TERMINAL = "terminal"
    MOVE_CAP = "move_cap"


@dataclass(frozen=True, slots=True)
class MoveCapRecord:
    """Evaluation-only telemetry for a game stopped before a terminal result."""

    termination: ClassVar[EvaluationTermination] = EvaluationTermination.MOVE_CAP

    board_size: int
    seed: int | None
    move_cap: int
    player_x: PlayerDescriptor
    player_o: PlayerDescriptor
    moves: tuple[Coordinate | Move, ...]
    duration_seconds: float
    ai_nodes: int
    ai_think_seconds: float
    ai_max_depth: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.board_size, bool)
            or not isinstance(self.board_size, int)
            or self.board_size < 5
        ):
            raise ValueError("board_size must be an integer of at least 5")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")
        _positive_integer("move_cap", self.move_cap)
        if not isinstance(self.player_x, PlayerDescriptor):
            raise ValueError("player_x must be a PlayerDescriptor")
        if not isinstance(self.player_o, PlayerDescriptor):
            raise ValueError("player_o must be a PlayerDescriptor")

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

        moves, state = _replay_history(self.moves, self.board_size)
        if state.result is not GameResult.IN_PROGRESS:
            raise ValueError("move-cap replay must remain in progress")
        if state.board.occupied_count != self.move_cap:
            raise ValueError("move history must reach exactly move_cap")
        object.__setattr__(self, "moves", moves)

    def to_dict(self) -> dict[str, object]:
        return {
            "termination": self.termination.value,
            "board_size": self.board_size,
            "seed": self.seed,
            "move_cap": self.move_cap,
            "player_x": self.player_x.to_dict(),
            "player_o": self.player_o.to_dict(),
            "moves": [
                [row, column]
                for row, column in cast(tuple[Coordinate, ...], self.moves)
            ],
            "duration_seconds": self.duration_seconds,
            "ai_nodes": self.ai_nodes,
            "ai_think_seconds": self.ai_think_seconds,
            "ai_max_depth": self.ai_max_depth,
        }


@dataclass(frozen=True, slots=True)
class EvaluationGame:
    """One recorded game plus tournament-relative side and depth metadata."""

    record: MatchRecord | MoveCapRecord
    agent_a_player: int
    depth_total: int
    decision_count: int

    @property
    def move_sequence(self) -> tuple[tuple[int, int], ...]:
        return cast(tuple[tuple[int, int], ...], self.record.moves)

    @property
    def termination(self) -> EvaluationTermination:
        if isinstance(self.record, MoveCapRecord):
            return EvaluationTermination.MOVE_CAP
        return EvaluationTermination.TERMINAL

    def to_dict(self) -> dict[str, object]:
        capped = isinstance(self.record, MoveCapRecord)
        return {
            "agent_a_player": self.agent_a_player,
            "depth_total": self.depth_total,
            "decision_count": self.decision_count,
            "termination": self.termination.value,
            "match": None if capped else self.record.to_dict(),
            "move_cap": self.record.to_dict() if capped else None,
        }


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Aggregate one exact collection of seeded games from agent A's view."""

    agent_a: str
    agent_b: str
    games_requested: int
    size: int
    seed: int
    move_cap: int
    games: tuple[EvaluationGame, ...]

    @property
    def games_played(self) -> int:
        return len(self.games)

    @property
    def wins(self) -> int:
        return sum(self._outcome(game) == "wins" for game in self.games)

    @property
    def draws(self) -> int:
        return sum(self._outcome(game) == "draws" for game in self.games)

    @property
    def losses(self) -> int:
        return sum(self._outcome(game) == "losses" for game in self.games)

    @property
    def move_caps(self) -> int:
        return sum(self._outcome(game) == "move_caps" for game in self.games)

    @property
    def result_counts(self) -> dict[str, int]:
        return {
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "move_caps": self.move_caps,
        }

    @property
    def move_sequences(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        return tuple(game.move_sequence for game in self.games)

    @property
    def average_move_seconds(self) -> float:
        decisions = self._decision_count
        return self._total_think_seconds / decisions if decisions else 0.0

    @property
    def average_nodes_per_move(self) -> float:
        decisions = self._decision_count
        return self._total_nodes / decisions if decisions else 0.0

    @property
    def average_depth(self) -> float:
        decisions = self._decision_count
        return self._total_depth / decisions if decisions else 0.0

    @property
    def _decision_count(self) -> int:
        return sum(game.decision_count for game in self.games)

    @property
    def _total_think_seconds(self) -> float:
        return sum(game.record.ai_think_seconds for game in self.games)

    @property
    def _total_nodes(self) -> int:
        return sum(game.record.ai_nodes for game in self.games)

    @property
    def _total_depth(self) -> int:
        return sum(game.depth_total for game in self.games)

    def _outcome(self, game: EvaluationGame) -> str:
        record = game.record
        if isinstance(record, MoveCapRecord):
            return "move_caps"
        result = record.result
        if result == GameResult.DRAW.value:
            return "draws"
        agent_a_won = (
            result == GameResult.X_WINS.value and game.agent_a_player == PLAYER_X
        ) or (result == GameResult.O_WINS.value and game.agent_a_player == PLAYER_O)
        return "wins" if agent_a_won else "losses"

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 2,
            "report_type": "evaluation",
            "agent_a": self.agent_a,
            "agent_b": self.agent_b,
            "games_requested": self.games_requested,
            "games_played": self.games_played,
            "board_size": self.size,
            "seed": self.seed,
            "move_cap": self.move_cap,
            "result_counts": self.result_counts,
            "averages": {
                "move_seconds": self.average_move_seconds,
                "nodes_per_move": self.average_nodes_per_move,
                "depth": self.average_depth,
            },
            "games": [game.to_dict() for game in self.games],
        }


def run_match(
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    *,
    size: int,
    seed: int | None,
    move_cap: int,
    agent_a_player: int = PLAYER_X,
    agent_a_name: str = "agent-a",
    agent_b_name: str = "agent-b",
) -> EvaluationGame:
    """Play one headless match, rejecting illegal agent decisions immediately."""
    _validate_match_inputs(size, seed, move_cap, agent_a_player)
    if not hasattr(agent_a, "choose_move") or not hasattr(agent_b, "choose_move"):
        raise ValueError("agents must provide choose_move(state)")

    state = GameState(size=size, mode=GameMode.AI_VS_AI)
    agents = (
        {PLAYER_X: agent_a, PLAYER_O: agent_b}
        if agent_a_player == PLAYER_X
        else {PLAYER_X: agent_b, PLAYER_O: agent_a}
    )
    labels = (
        {PLAYER_X: agent_a_name, PLAYER_O: agent_b_name}
        if agent_a_player == PLAYER_X
        else {PLAYER_X: agent_b_name, PLAYER_O: agent_a_name}
    )
    observed_names = {
        PLAYER_X: type(agents[PLAYER_X]).__name__,
        PLAYER_O: type(agents[PLAYER_O]).__name__,
    }
    total_nodes = 0
    total_think_seconds = 0.0
    max_depth = 0
    depth_total = 0
    decision_count = 0
    started = perf_counter()

    while (
        state.result is GameResult.IN_PROGRESS and state.board.occupied_count < move_cap
    ):
        player = state.current_player
        decision = agents[player].choose_move(state.copy())
        _validate_decision(decision, state)
        observed_names[player] = decision.agent_name
        metrics = decision.metrics
        total_nodes += metrics.nodes
        total_think_seconds += metrics.elapsed_seconds
        max_depth = max(max_depth, metrics.depth)
        depth_total += metrics.depth
        decision_count += 1
        move = decision.move
        if move is None:  # guarded by _validate_decision; keeps the contract local
            raise IllegalAgentMoveError("agent returned no move for an active game")
        row, column = move
        state.make_move(row, column)

    player_x = PlayerDescriptor(
        kind="ai", name=labels[PLAYER_X], agent_name=observed_names[PLAYER_X]
    )
    player_o = PlayerDescriptor(
        kind="ai", name=labels[PLAYER_O], agent_name=observed_names[PLAYER_O]
    )
    moves = tuple(move.position for move in state.board.moves)
    duration_seconds = perf_counter() - started
    record: MatchRecord | MoveCapRecord
    if state.result is GameResult.IN_PROGRESS:
        record = MoveCapRecord(
            board_size=size,
            seed=seed,
            move_cap=move_cap,
            player_x=player_x,
            player_o=player_o,
            moves=moves,
            duration_seconds=duration_seconds,
            ai_nodes=total_nodes,
            ai_think_seconds=total_think_seconds,
            ai_max_depth=max_depth,
        )
    else:
        record = MatchRecord(
            board_size=size,
            seed=seed,
            player_x=player_x,
            player_o=player_o,
            result=state.result,
            moves=moves,
            duration_seconds=duration_seconds,
            ai_nodes=total_nodes,
            ai_think_seconds=total_think_seconds,
            ai_max_depth=max_depth,
        )
    return EvaluationGame(
        record=record,
        agent_a_player=agent_a_player,
        depth_total=depth_total,
        decision_count=decision_count,
    )


def run_evaluation(
    agent_a: str,
    agent_b: str,
    *,
    games: int,
    size: int,
    seed: int,
    move_cap: int,
) -> EvaluationSummary:
    """Run exactly ``games`` matches with deterministic seeds and alternating sides."""
    normalized_a = _validate_agent_spec(agent_a)
    normalized_b = _validate_agent_spec(agent_b)
    _positive_integer("games", games)
    if isinstance(size, bool) or not isinstance(size, int) or size < 5:
        raise ValueError("size must be an integer of at least 5")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    _positive_integer("move_cap", move_cap)

    played: list[EvaluationGame] = []
    for game_index in range(games):
        game_seed = seed + game_index * _GAME_SEED_STEP
        agent_a_player = PLAYER_X if game_index % 2 == 0 else PLAYER_O
        played.append(
            run_match(
                create_agent(normalized_a, seed=game_seed),
                create_agent(normalized_b, seed=game_seed),
                size=size,
                seed=game_seed,
                move_cap=move_cap,
                agent_a_player=agent_a_player,
                agent_a_name=normalized_a,
                agent_b_name=normalized_b,
            )
        )

    return EvaluationSummary(
        agent_a=normalized_a,
        agent_b=normalized_b,
        games_requested=games,
        size=size,
        seed=seed,
        move_cap=move_cap,
        games=tuple(played),
    )


def format_summary(summary: EvaluationSummary) -> str:
    """Return a concise fixed-column report suitable for a terminal."""
    return "\n".join(
        (
            f"Evaluation: {summary.agent_a} vs {summary.agent_b}",
            "games  wins  draws  losses  caps  avg move(s)  avg nodes  avg depth",
            (
                f"{summary.games_played:>5}  {summary.wins:>4}  "
                f"{summary.draws:>5}  {summary.losses:>6}  "
                f"{summary.move_caps:>4}  "
                f"{summary.average_move_seconds:>11.6f}  "
                f"{summary.average_nodes_per_move:>9.2f}  "
                f"{summary.average_depth:>9.2f}"
            ),
        )
    )


def _validate_agent_spec(spec: str) -> str:
    if not isinstance(spec, str):
        raise ValueError("agent specification must be a string")
    normalized = spec.strip().lower()
    if normalized not in AGENT_SPECS:
        choices = ", ".join(AGENT_SPECS)
        raise ValueError(f"unknown agent {spec!r}; choose one of: {choices}")
    return normalized


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_match_inputs(
    size: int, seed: int | None, move_cap: int, agent_a_player: int
) -> None:
    if isinstance(size, bool) or not isinstance(size, int) or size < 5:
        raise ValueError("size must be an integer of at least 5")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or None")
    _positive_integer("move_cap", move_cap)
    if type(agent_a_player) is not int or agent_a_player not in (PLAYER_X, PLAYER_O):
        raise ValueError("agent_a_player must be PLAYER_X or PLAYER_O")


def _validate_decision(decision: object, state: GameState) -> None:
    if not isinstance(decision, AIDecision):
        raise IllegalAgentMoveError("agent must return an AIDecision")
    move = decision.move
    if move is None:
        raise IllegalAgentMoveError("agent returned no move for an active game")
    if (
        not isinstance(move, tuple)
        or len(move) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in move)
    ):
        raise IllegalAgentMoveError("agent move must be an integer coordinate tuple")
    row, column = move
    if not state.board.in_bounds(row, column):
        raise IllegalAgentMoveError(f"agent move is out of bounds: {move}")
    if state.board.cells[row][column] != EMPTY:
        raise IllegalAgentMoveError(f"agent move is occupied: {move}")


def _write_json(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(serialized)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", choices=AGENT_SPECS, required=True)
    parser.add_argument("--agent-b", choices=AGENT_SPECS, required=True)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--move-cap", type=int, default=81)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = run_evaluation(
            args.agent_a,
            args.agent_b,
            games=args.games,
            size=args.size,
            seed=args.seed,
            move_cap=args.move_cap,
        )
        payload = summary.to_dict()
        if args.output is not None:
            _write_json(args.output, payload)
        print(format_summary(summary), file=sys.stderr)
        print(json.dumps(payload, sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as error:
        print(f"evaluation failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AGENT_SPECS",
    "EvaluationGame",
    "EvaluationSummary",
    "EvaluationTermination",
    "IllegalAgentMoveError",
    "MoveCapRecord",
    "create_agent",
    "format_summary",
    "main",
    "run_evaluation",
    "run_match",
]
