"""Seeded nearby-random agent used by the Easy difficulty."""

import hashlib
import random
from time import perf_counter

from config import EASY_CANDIDATE_RADIUS
from game.game_state import GameResult, GameState

from .base_agent import BaseAgent
from .evaluator import evaluate_board, rank_moves
from .models import AIDecision, SearchMetrics
from .move_generator import generate_candidates


class RandomAgent(BaseAgent):
    """Choose uniformly with position-derived seeded or private unseeded randomness."""

    radius = EASY_CANDIDATE_RADIUS

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed
        self._random = random.Random(seed)

    def choose_move(self, state: GameState) -> AIDecision:
        started = perf_counter()
        if state.result is not GameResult.IN_PROGRESS:
            return AIDecision(
                move=None,
                evaluation=evaluate_board(state.board, state.current_player),
                candidates=(),
                metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
                principal_variation=(),
                agent_name="Easy Random",
            )

        moves = generate_candidates(state.board, radius=self.radius)
        ranked = rank_moves(state.board, moves, state.current_player)
        move = None
        if moves:
            chooser = self._random
            if self._seed is not None:
                position = (
                    self._seed,
                    state.board.key(),
                    state.current_player,
                    tuple(moves),
                )
                digest = hashlib.sha256(repr(position).encode("ascii")).digest()
                chooser = random.Random(int.from_bytes(digest, "big"))
            move = chooser.choice(moves)
        score_by_move = {candidate.move: candidate.score for candidate in ranked}
        evaluation = score_by_move[move] if move is not None else 0.0
        return AIDecision(
            move=move,
            evaluation=evaluation,
            candidates=tuple(ranked),
            metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
            principal_variation=(move,) if move is not None else (),
            agent_name="Easy Random",
        )


__all__ = ["RandomAgent"]
