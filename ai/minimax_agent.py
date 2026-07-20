"""Deterministic fixed-depth Minimax with optional Alpha-Beta pruning."""

from dataclasses import dataclass
from math import inf, isfinite
from time import perf_counter

from config import (
    HARD_CANDIDATE_RADIUS,
    HARD_SEARCH_DEPTH,
    HARD_SEARCH_TOP_K,
    WIN_SCORE,
)
from game.game_state import GameResult, GameState

from .base_agent import BaseAgent
from .evaluator import evaluate_board, score_move
from .models import AIDecision, CandidateScore, SearchMetrics
from .move_generator import generate_candidates

Move = tuple[int, int]


class _SearchTimeout(Exception):
    """Internal cooperative deadline signal."""


@dataclass(slots=True)
class _SearchStats:
    nodes: int = 0
    prunes: int = 0


class MinimaxAgent(BaseAgent):
    """Search one fixed-depth tree using a shared Minimax/Alpha-Beta core."""

    def __init__(
        self,
        depth: int = HARD_SEARCH_DEPTH,
        use_alpha_beta: bool = True,
        radius: int = HARD_CANDIDATE_RADIUS,
        top_k: int = HARD_SEARCH_TOP_K,
        time_limit_seconds: float | None = None,
    ) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        if not isinstance(use_alpha_beta, bool):
            raise ValueError("use_alpha_beta must be a boolean")
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
            raise ValueError("radius must be a positive integer")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if (
            time_limit_seconds is not None
            and (
                isinstance(time_limit_seconds, bool)
                or not isinstance(time_limit_seconds, (int, float))
                or time_limit_seconds <= 0
                or not isfinite(time_limit_seconds)
            )
        ):
            raise ValueError("time_limit_seconds must be positive or None")

        self.depth = depth
        self.use_alpha_beta = use_alpha_beta
        self.radius = radius
        self.top_k = top_k
        self.time_limit_seconds = (
            float(time_limit_seconds) if time_limit_seconds is not None else None
        )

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
        deadline = (
            started + self.time_limit_seconds
            if self.time_limit_seconds is not None
            else None
        )
        stats = _SearchStats()
        root_scores: list[CandidateScore] = []
        root_variations: dict[Move, tuple[Move, ...]] = {}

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
            )
            completed_depth = self.depth
        except _SearchTimeout:
            if root_scores:
                chosen = max(root_scores, key=lambda candidate: candidate.score)
                evaluation = chosen.score
                principal_variation = root_variations[chosen.move]
            else:
                evaluation = evaluate_board(search_state.board, root_player)
                principal_variation = (fallback,)

        if root_scores:
            ranked_candidates = tuple(
                sorted(root_scores, key=lambda candidate: -candidate.score)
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
                elapsed_seconds=perf_counter() - started,
            ),
            principal_variation=principal_variation,
            agent_name=agent_name,
        )

    def _search(
        self,
        state: GameState,
        *,
        depth_remaining: int,
        root_player: int,
        ply: int,
        alpha: float,
        beta: float,
        deadline: float | None,
        stats: _SearchStats,
        root_scores: list[CandidateScore],
        root_variations: dict[Move, tuple[Move, ...]],
    ) -> tuple[float, tuple[Move, ...]]:
        stats.nodes += 1
        self._check_deadline(deadline)

        terminal_score = self._terminal_score(state.result, root_player, ply)
        if terminal_score is not None:
            return terminal_score, ()
        if depth_remaining == 0:
            return evaluate_board(state.board, root_player), ()

        moves = self._ordered_moves(state, deadline)
        if not moves:
            return 0.0, ()

        maximizing = state.current_player == root_player
        best_score = -inf if maximizing else inf
        best_pv: tuple[Move, ...] = ()

        for move_index, move in enumerate(moves):
            self._check_deadline(deadline)
            state.make_move(*move)
            try:
                child_score, child_pv = self._search(
                    state,
                    depth_remaining=depth_remaining - 1,
                    root_player=root_player,
                    ply=ply + 1,
                    alpha=alpha,
                    beta=beta,
                    deadline=deadline,
                    stats=stats,
                    root_scores=root_scores,
                    root_variations=root_variations,
                )
            finally:
                state.undo_move()

            if ply == 0:
                root_scores.append(CandidateScore(move, child_score))
                root_variations[move] = (move, *child_pv)

            if maximizing:
                if child_score > best_score:
                    best_score = child_score
                    best_pv = (move, *child_pv)
                if self.use_alpha_beta and ply > 0:
                    alpha = max(alpha, best_score)
            else:
                if child_score < best_score:
                    best_score = child_score
                    best_pv = (move, *child_pv)
                if self.use_alpha_beta and ply > 0:
                    beta = min(beta, best_score)

            if (
                self.use_alpha_beta
                and beta <= alpha
                and move_index < len(moves) - 1
            ):
                stats.prunes += 1
                break

        return best_score, best_pv

    def _ordered_moves(
        self, state: GameState, deadline: float | None
    ) -> list[Move]:
        scored: list[CandidateScore] = []
        for move in generate_candidates(state.board, radius=self.radius):
            self._check_deadline(deadline)
            scored.append(
                CandidateScore(move, score_move(state.board, move, state.current_player))
            )
            self._check_deadline(deadline)
        scored.sort(key=lambda candidate: (-candidate.score, candidate.move))
        return [candidate.move for candidate in scored[: self.top_k]]

    @staticmethod
    def _terminal_score(
        result: GameResult, root_player: int, ply: int
    ) -> float | None:
        if result is GameResult.IN_PROGRESS:
            return None
        if result is GameResult.DRAW:
            return 0.0
        root_won = (result is GameResult.X_WINS and root_player == 1) or (
            result is GameResult.O_WINS and root_player == -1
        )
        return WIN_SCORE - ply if root_won else -WIN_SCORE + ply

    @staticmethod
    def _check_deadline(deadline: float | None) -> None:
        if deadline is not None and perf_counter() >= deadline:
            raise _SearchTimeout


__all__ = ["MinimaxAgent"]
