"""Validation boundary for immutable AI decision payloads."""

from math import isfinite

from ai.models import AIDecision, CandidateScore, SearchMetrics
from game.constants import EMPTY
from game.game_state import GameResult, GameState


def validate_decision_payload(
    decision: object,
    state: GameState,
) -> tuple[int, int]:
    """Validate one AI decision against ``state`` and return its selected move."""

    if not isinstance(decision, AIDecision):
        raise ValueError("AI must return an AIDecision")
    selected_move = _validate_position(state, "move", decision.move)
    _validate_finite_number("evaluation", decision.evaluation)
    if not isinstance(decision.candidates, tuple):
        raise ValueError("AI decision candidates must be a tuple")
    candidate_positions: set[tuple[int, int]] = set()
    selected_scores: list[float | int] = []
    for index, candidate in enumerate(decision.candidates):
        if not isinstance(candidate, CandidateScore):
            raise ValueError(f"AI candidate {index} must be a CandidateScore")
        position = _validate_position(state, f"candidate {index} move", candidate.move)
        if position in candidate_positions:
            raise ValueError(f"AI candidate moves must be unique: {position}")
        candidate_positions.add(position)
        row, column = position
        if state.board.cells[row][column] != EMPTY:
            raise ValueError(f"AI candidate move is occupied: {position}")
        _validate_finite_number(f"candidate {index} score", candidate.score)
        if position == selected_move:
            selected_scores.append(candidate.score)
    if len(selected_scores) != 1:
        raise ValueError("AI selected move must appear exactly once in candidates")
    if selected_scores[0] != decision.evaluation:
        raise ValueError("AI selected candidate score must match evaluation")

    metrics = decision.metrics
    if not isinstance(metrics, SearchMetrics):
        raise ValueError("AI decision metrics must be SearchMetrics")
    for field in ("depth", "nodes", "prunes", "table_hits"):
        value = getattr(metrics, field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"metrics.{field} must be a non-negative integer")
    _validate_finite_number(
        "metrics.elapsed_seconds",
        metrics.elapsed_seconds,
        nonnegative=True,
    )

    if not isinstance(decision.principal_variation, tuple):
        raise ValueError("AI principal variation must be a tuple")
    if not decision.principal_variation:
        raise ValueError("AI principal variation must not be empty")
    if decision.principal_variation[0] != selected_move:
        raise ValueError("AI principal variation must begin with selected move")
    variation_state = state.copy()
    for index, position in enumerate(decision.principal_variation):
        row, column = _validate_position(
            variation_state,
            f"principal variation {index}",
            position,
        )
        if variation_state.result is not GameResult.IN_PROGRESS:
            raise ValueError(
                "AI principal variation cannot continue after a terminal move"
            )
        if variation_state.board.cells[row][column] != EMPTY:
            raise ValueError(
                f"AI principal variation move is occupied: {(row, column)}"
            )
        variation_state.make_move(row, column)
    if not isinstance(decision.agent_name, str) or not decision.agent_name.strip():
        raise ValueError("AI agent_name must be a non-empty string")
    return selected_move


def _validate_position(
    state: GameState,
    name: str,
    position: object,
) -> tuple[int, int]:
    if (
        not isinstance(position, tuple)
        or len(position) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) for value in position
        )
    ):
        raise ValueError(f"AI {name} must be an integer coordinate tuple")
    row, column = position
    if not state.board.in_bounds(row, column):
        raise ValueError(f"AI {name} is out of bounds: {position}")
    return row, column


def _validate_finite_number(
    name: str,
    value: object,
    *,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        qualifier = "finite non-negative" if nonnegative else "finite"
        raise ValueError(f"{name} must be a {qualifier} number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        qualifier = "finite non-negative" if nonnegative else "finite"
        raise ValueError(f"{name} must be a {qualifier} number") from error
    if not isfinite(normalized) or (nonnegative and normalized < 0):
        qualifier = "finite non-negative" if nonnegative else "finite"
        raise ValueError(f"{name} must be a {qualifier} number")
    return normalized


__all__ = ["validate_decision_payload"]
