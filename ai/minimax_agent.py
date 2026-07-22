"""Deterministic fixed-depth Minimax with optional Alpha-Beta pruning."""

from math import inf, isfinite
from threading import Event
from time import perf_counter

from config import HARD_CANDIDATE_RADIUS, HARD_SEARCH_DEPTH, HARD_SEARCH_TOP_K
from game.game_state import GameResult, GameState

from .base_agent import BaseAgent
from .evaluator import evaluate_board, score_move
from .models import AIDecision, CandidateScore, SearchMetrics
from .move_generator import generate_candidates
from ._search_core import (
    _SearchCore,
    _SearchStats,
    _SearchTimeout,
    search_cancellation,
)
from .transposition_table import TranspositionTable

Move = tuple[int, int]


class MinimaxAgent(_SearchCore, BaseAgent):
    """Search one fixed-depth tree using a shared Minimax/Alpha-Beta core."""

    def __init__(
        self,
        depth: int = HARD_SEARCH_DEPTH,
        use_alpha_beta: bool = True,
        radius: int = HARD_CANDIDATE_RADIUS,
        top_k: int = HARD_SEARCH_TOP_K,
        time_limit_seconds: float | None = None,
        use_move_ordering: bool = True,
        use_transposition_table: bool = False,
        transposition_table_size: int = 50_000,
    ) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        if not isinstance(use_alpha_beta, bool):
            raise ValueError("use_alpha_beta must be a boolean")
        if not isinstance(use_move_ordering, bool):
            raise ValueError("use_move_ordering must be a boolean")
        if not isinstance(use_transposition_table, bool):
            raise ValueError("use_transposition_table must be a boolean")
        if (
            isinstance(transposition_table_size, bool)
            or not isinstance(transposition_table_size, int)
            or transposition_table_size < 1
        ):
            raise ValueError("transposition_table_size must be a positive integer")
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
            raise ValueError("radius must be a positive integer")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        normalized_time_limit: float | None = None
        if time_limit_seconds is not None:
            if isinstance(time_limit_seconds, bool) or not isinstance(
                time_limit_seconds, (int, float)
            ):
                raise ValueError("time_limit_seconds must be positive or None")
            try:
                normalized_time_limit = float(time_limit_seconds)
            except (OverflowError, TypeError, ValueError) as error:
                raise ValueError(
                    "time_limit_seconds must be positive or None"
                ) from error
            if normalized_time_limit <= 0 or not isfinite(normalized_time_limit):
                raise ValueError("time_limit_seconds must be positive or None")

        self.depth = depth
        self.use_alpha_beta = use_alpha_beta
        self.radius = radius
        self.top_k = top_k
        self.time_limit_seconds = normalized_time_limit
        self.use_move_ordering = use_move_ordering
        self.use_transposition_table = use_transposition_table
        self.transposition_table_size = transposition_table_size

    def choose_move_cancellable(
        self,
        state: GameState,
        cancellation_event: Event,
    ) -> AIDecision:
        """Search with a coordinator-owned cooperative cancellation signal."""

        with search_cancellation(cancellation_event):
            return self.choose_move(state)

    def choose_move(self, state: GameState) -> AIDecision:
        started = perf_counter()
        search_state = state.copy()
        root_player = search_state.current_player
        agent_name = "Alpha-Beta" if self.use_alpha_beta else "Plain Minimax"

        if search_state.result is not GameResult.IN_PROGRESS:
            return AIDecision(
                move=None,
                evaluation=evaluate_board(search_state.board, root_player),
                candidates=(),
                metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
                principal_variation=(),
                agent_name=agent_name,
            )

        raw_moves = generate_candidates(search_state.board, radius=self.radius)
        if not raw_moves:
            return AIDecision(
                move=None,
                evaluation=evaluate_board(search_state.board, root_player),
                candidates=(),
                metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
                principal_variation=(),
                agent_name=agent_name,
            )

        fallback = raw_moves[0]
        fallback_score = score_move(search_state.board, fallback, root_player)
        deadline = (
            started + self.time_limit_seconds
            if self.time_limit_seconds is not None
            else None
        )
        stats = _SearchStats()
        root_scores: list[CandidateScore] = []
        root_variations: dict[Move, tuple[Move, ...]] = {}
        table = (
            TranspositionTable(self.transposition_table_size)
            if self.use_transposition_table
            else None
        )

        completed_depth = 0
        try:
            evaluation, principal_variation = self._search(
                search_state,
                depth_remaining=self.depth,
                root_player=root_player,
                ply=0,
                alpha=-inf,
                beta=inf,
                deadline=deadline,
                stats=stats,
                root_scores=root_scores,
                root_variations=root_variations,
                table=table,
            )
            completed_depth = self.depth
        except _SearchTimeout:
            if root_scores:
                chosen = max(root_scores, key=lambda candidate: candidate.score)
                evaluation = chosen.score
                principal_variation = root_variations[chosen.move]
            else:
                evaluation = fallback_score
                principal_variation = (fallback,)

        if root_scores:
            ranked_candidates = tuple(
                sorted(
                    root_scores,
                    key=lambda candidate: (-candidate.score, candidate.move),
                )
            )
            move = ranked_candidates[0].move
            evaluation = ranked_candidates[0].score
            if not principal_variation or principal_variation[0] != move:
                principal_variation = (move,)
        else:
            move = fallback
            ranked_candidates = (CandidateScore(move, evaluation),)

        return AIDecision(
            move=move,
            evaluation=evaluation,
            candidates=ranked_candidates,
            metrics=SearchMetrics(
                depth=completed_depth,
                nodes=stats.nodes,
                prunes=stats.prunes,
                table_hits=stats.table_hits,
                elapsed_seconds=perf_counter() - started,
            ),
            principal_variation=principal_variation,
            agent_name=agent_name,
        )


__all__ = ["MinimaxAgent"]
