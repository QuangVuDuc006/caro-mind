"""Iterative-deepening Expert search with a bounded transposition table."""

from collections.abc import Mapping
from math import inf, isfinite
from threading import Event
from time import perf_counter

from config import (
    EXPERT_CANDIDATE_RADIUS,
    EXPERT_SEARCH_MAX_DEPTH,
    EXPERT_SEARCH_TOP_K_BY_DEPTH,
    EXPERT_TIME_LIMIT_SECONDS,
    EXPERT_TRANSPOSITION_TABLE_SIZE,
)
from game.game_state import GameResult, GameState

from ._search_core import _SearchStats, _SearchTimeout
from .evaluator import evaluate_board
from .minimax_agent import MinimaxAgent
from .models import AIDecision, CandidateScore, SearchMetrics
from .move_generator import generate_candidates
from .transposition_table import TranspositionTable

Move = tuple[int, int]


class ExpertAgent(MinimaxAgent):
    """Publish only fully completed iterations under one absolute deadline."""

    def __init__(
        self,
        max_depth: int = EXPERT_SEARCH_MAX_DEPTH,
        time_limit_seconds: float | None = EXPERT_TIME_LIMIT_SECONDS,
        top_k_by_depth: Mapping[int, int] | None = None,
        table_size: int = EXPERT_TRANSPOSITION_TABLE_SIZE,
    ) -> None:
        if (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer")
        if time_limit_seconds is not None and (
            isinstance(time_limit_seconds, bool)
            or not isinstance(time_limit_seconds, (int, float))
            or time_limit_seconds <= 0
            or not isfinite(time_limit_seconds)
        ):
            raise ValueError("time_limit_seconds must be positive and finite or None")
        if (
            isinstance(table_size, bool)
            or not isinstance(table_size, int)
            or table_size < 1
        ):
            raise ValueError("table_size must be a positive integer")

        configured_schedule = (
            EXPERT_SEARCH_TOP_K_BY_DEPTH if top_k_by_depth is None else top_k_by_depth
        )
        if not isinstance(configured_schedule, Mapping) or not configured_schedule:
            raise ValueError("top_k_by_depth must be a non-empty mapping")
        schedule: dict[int, int] = {}
        for depth, limit in configured_schedule.items():
            if (
                isinstance(depth, bool)
                or not isinstance(depth, int)
                or depth < 1
                or isinstance(limit, bool)
                or not isinstance(limit, int)
                or limit < 1
            ):
                raise ValueError(
                    "top_k_by_depth must map positive integer depths to "
                    "positive integer limits"
                )
            schedule[depth] = limit

        self.max_depth = max_depth
        self.top_k_by_depth = dict(sorted(schedule.items()))
        self.table = TranspositionTable(table_size)
        self._table_root: tuple[tuple[tuple[int, ...], ...], int] | None = None
        super().__init__(
            depth=max_depth,
            use_alpha_beta=True,
            radius=EXPERT_CANDIDATE_RADIUS,
            top_k=max(schedule.values()),
            time_limit_seconds=time_limit_seconds,
        )

    def choose_move_cancellable(
        self,
        state: GameState,
        cancellation_event: Event,
    ) -> AIDecision:
        try:
            return super().choose_move_cancellable(state, cancellation_event)
        finally:
            if cancellation_event.is_set():
                self.table.clear()
                self._table_root = None

    def choose_move(self, state: GameState) -> AIDecision:
        started = perf_counter()
        deadline = (
            started + self.time_limit_seconds
            if self.time_limit_seconds is not None
            else None
        )
        search_state = state.copy()
        root_player = search_state.current_player
        self._prepare_table(search_state)

        if search_state.result is not GameResult.IN_PROGRESS:
            return self._empty_decision(search_state, root_player, started)

        raw_moves = generate_candidates(search_state.board, radius=self.radius)
        if not raw_moves:
            return self._empty_decision(search_state, root_player, started)

        fallback = raw_moves[0]
        stats = _SearchStats()
        completed_depth = 0
        completed_candidates: tuple[CandidateScore, ...] = ()
        completed_pv: tuple[Move, ...] = ()
        completed_evaluation = evaluate_board(search_state.board, root_player)

        for depth in range(1, self.max_depth + 1):
            root_scores: list[CandidateScore] = []
            root_variations: dict[Move, tuple[Move, ...]] = {}
            try:
                _, principal_variation = self._search(
                    search_state,
                    depth_remaining=depth,
                    root_player=root_player,
                    ply=0,
                    alpha=-inf,
                    beta=inf,
                    deadline=deadline,
                    stats=stats,
                    root_scores=root_scores,
                    root_variations=root_variations,
                    table=self.table,
                    pv_hint=completed_pv,
                    following_pv=True,
                )
            except _SearchTimeout:
                break

            if not root_scores:
                break
            completed_candidates = tuple(
                sorted(
                    root_scores,
                    key=lambda candidate: (-candidate.score, candidate.move),
                )
            )
            chosen = completed_candidates[0]
            completed_depth = depth
            completed_evaluation = chosen.score
            completed_pv = root_variations.get(chosen.move, principal_variation)
            if not completed_pv or completed_pv[0] != chosen.move:
                completed_pv = (chosen.move,)

        if completed_depth:
            move = completed_candidates[0].move
            candidates = completed_candidates
            principal_variation = completed_pv
            evaluation = completed_evaluation
        else:
            move = fallback
            evaluation = completed_evaluation
            candidates = (CandidateScore(move, evaluation),)
            principal_variation = (move,)

        return AIDecision(
            move=move,
            evaluation=evaluation,
            candidates=candidates,
            metrics=SearchMetrics(
                depth=completed_depth,
                nodes=stats.nodes,
                prunes=stats.prunes,
                table_hits=stats.table_hits,
                elapsed_seconds=perf_counter() - started,
            ),
            principal_variation=principal_variation,
            agent_name="Expert",
        )

    def _top_k_for_depth(self, depth_remaining: int) -> int:
        if depth_remaining in self.top_k_by_depth:
            return self.top_k_by_depth[depth_remaining]
        lower_depths = [
            depth for depth in self.top_k_by_depth if depth <= depth_remaining
        ]
        if lower_depths:
            return self.top_k_by_depth[max(lower_depths)]
        return self.top_k_by_depth[min(self.top_k_by_depth)]

    def _prepare_table(self, state: GameState) -> None:
        root = state.board.key(), state.current_player
        if self._table_root is not None and root != self._table_root:
            self.table.clear()
        self._table_root = root

    @staticmethod
    def _empty_decision(
        state: GameState, root_player: int, started: float
    ) -> AIDecision:
        return AIDecision(
            move=None,
            evaluation=evaluate_board(state.board, root_player),
            candidates=(),
            metrics=SearchMetrics(elapsed_seconds=perf_counter() - started),
            principal_variation=(),
            agent_name="Expert",
        )


__all__ = ["ExpertAgent"]
