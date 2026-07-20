"""Explainable tactical agent used by the Medium difficulty."""

from time import perf_counter

from config import MEDIUM_CANDIDATE_RADIUS
from game.board import Board
from game.game_state import GameResult, GameState
from game.rules import check_win_from

from .base_agent import BaseAgent
from .evaluator import evaluate_board, rank_moves
from .models import AIDecision, SearchMetrics
from .move_generator import generate_candidates


def _is_winning_move(board: Board, move: tuple[int, int], player: int) -> bool:
    row, col = move
    board.make_move(row, col, player)
    try:
        return check_win_from(board, row, col)
    finally:
        board.undo_move()


class HeuristicAgent(BaseAgent):
    """Prefer a direct win, then a required block, then the shared heuristic."""

    radius = MEDIUM_CANDIDATE_RADIUS

    def choose_move(self, state: GameState) -> AIDecision:
        started = perf_counter()
        if state.result is not GameResult.IN_PROGRESS:
            return AIDecision(
                move=None,
                evaluation=evaluate_board(state.board, state.current_player),
                candidates=(),
                metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
                principal_variation=(),
                agent_name="Medium Heuristic",
            )

        player = state.current_player
        moves = generate_candidates(state.board, radius=self.radius)
        ranked = rank_moves(state.board, moves, player)
        score_by_move = {candidate.move: candidate.score for candidate in ranked}

        winning_moves = [
            move for move in moves if _is_winning_move(state.board, move, player)
        ]
        blocking_moves = [
            move for move in moves if _is_winning_move(state.board, move, -player)
        ]
        if winning_moves:
            move = winning_moves[0]
        elif blocking_moves:
            move = blocking_moves[0]
        else:
            move = ranked[0].move if ranked else None

        return AIDecision(
            move=move,
            evaluation=score_by_move[move] if move is not None else 0.0,
            candidates=tuple(ranked),
            metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
            principal_variation=(move,) if move is not None else (),
            agent_name="Medium Heuristic",
        )


__all__ = ["HeuristicAgent"]
