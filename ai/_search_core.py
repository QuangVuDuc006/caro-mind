"""Private recursive search infrastructure shared by search agents."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import inf
from threading import Event
from time import perf_counter
from typing import Hashable

from config import WIN_SCORE
from game.game_state import GameResult, GameState

from .evaluator import evaluate_board, score_move
from .models import CandidateScore
from .move_generator import generate_candidates
from .transposition_table import BoundType, TranspositionEntry, TranspositionTable

Move = tuple[int, int]


class _SearchTimeout(Exception):
    """Internal cooperative deadline or cancellation signal."""


_SEARCH_CANCELLATION: ContextVar[Event | None] = ContextVar(
    "caromind_search_cancellation",
    default=None,
)


@contextmanager
def search_cancellation(cancellation_event: Event) -> Iterator[None]:
    """Scope a coordinator-owned cancellation signal to the current search."""

    token = _SEARCH_CANCELLATION.set(cancellation_event)
    try:
        yield
    finally:
        _SEARCH_CANCELLATION.reset(token)


@dataclass(slots=True)
class _SearchStats:
    nodes: int = 0
    prunes: int = 0
    table_hits: int = 0


class _SearchCore:
    """Recursive Minimax/Alpha-Beta mechanics shared by search policies."""

    use_alpha_beta: bool
    radius: int
    top_k: int
    use_move_ordering: bool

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
        table: TranspositionTable | None = None,
        pv_hint: tuple[Move, ...] = (),
        following_pv: bool = False,
    ) -> tuple[float, tuple[Move, ...]]:
        stats.nodes += 1
        self._check_deadline(deadline)

        original_alpha = alpha
        original_beta = beta
        table_key = None
        cached_move = None
        if table is not None:
            table_key = self._transposition_key(state, depth_remaining)
            cached = table.get(table_key)
            if cached is not None and cached.depth >= depth_remaining:
                stats.table_hits += 1
                cached_move = cached.best_move
                # Root children must still be traversed so candidate analytics
                # contain exact scores for every root move.
                if ply > 0:
                    if cached.bound is BoundType.EXACT:
                        return cached.score, self._cached_variation(state, cached)
                    if self.use_alpha_beta:
                        if cached.bound is BoundType.LOWER:
                            alpha = max(alpha, cached.score)
                        elif cached.bound is BoundType.UPPER:
                            beta = min(beta, cached.score)
                        if beta <= alpha:
                            return cached.score, self._cached_variation(state, cached)

        terminal_score = self._terminal_score(state.result, root_player, ply)
        if terminal_score is not None:
            self._store_entry(
                table,
                table_key,
                depth_remaining,
                terminal_score,
                BoundType.EXACT,
                None,
            )
            return terminal_score, ()
        if depth_remaining == 0:
            leaf_score = evaluate_board(state.board, root_player)
            self._store_entry(
                table,
                table_key,
                depth_remaining,
                leaf_score,
                BoundType.EXACT,
                None,
            )
            return leaf_score, ()

        preferred_move = cached_move
        if following_pv and ply < len(pv_hint):
            preferred_move = pv_hint[ply]
        moves = self._moves_for_search(
            state,
            deadline,
            depth_remaining=depth_remaining,
            preferred_move=preferred_move,
        )
        if not moves:
            self._store_entry(
                table,
                table_key,
                depth_remaining,
                0.0,
                BoundType.EXACT,
                None,
            )
            return 0.0, ()

        maximizing = state.current_player == root_player
        best_score = -inf if maximizing else inf
        best_pv: tuple[Move, ...] = ()
        best_move: Move | None = None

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
                    table=table,
                    pv_hint=pv_hint,
                    following_pv=(
                        following_pv and ply < len(pv_hint) and move == pv_hint[ply]
                    ),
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
                    best_move = move
                if self.use_alpha_beta and ply > 0:
                    alpha = max(alpha, best_score)
            else:
                if child_score < best_score:
                    best_score = child_score
                    best_pv = (move, *child_pv)
                    best_move = move
                if self.use_alpha_beta and ply > 0:
                    beta = min(beta, best_score)

            if self.use_alpha_beta and beta <= alpha and move_index < len(moves) - 1:
                stats.prunes += 1
                break

        bound = BoundType.EXACT
        if self.use_alpha_beta:
            if best_score <= original_alpha:
                bound = BoundType.UPPER
            elif best_score >= original_beta:
                bound = BoundType.LOWER
        self._store_entry(
            table,
            table_key,
            depth_remaining,
            best_score,
            bound,
            best_move,
        )
        return best_score, best_pv

    def _moves_for_search(
        self,
        state: GameState,
        deadline: float | None,
        *,
        depth_remaining: int,
        preferred_move: Move | None,
    ) -> list[Move]:
        ordered_moves = self._ordered_moves(state, deadline)
        moves = ordered_moves[: self._top_k_for_depth(depth_remaining)]
        if preferred_move in moves:
            moves.remove(preferred_move)
            moves.insert(0, preferred_move)
        return moves

    def _top_k_for_depth(self, depth_remaining: int) -> int:
        return self.top_k

    @staticmethod
    def _transposition_key(
        state: GameState, depth_remaining: int
    ) -> tuple[tuple[tuple[int, ...], ...], int, int]:
        return state.board.key(), state.current_player, depth_remaining

    @staticmethod
    def _cached_variation(
        state: GameState, entry: TranspositionEntry
    ) -> tuple[Move, ...]:
        move = entry.best_move
        if move is None:
            return ()
        row, col = move
        if not state.board.in_bounds(row, col) or state.board.cells[row][col] != 0:
            return ()
        return (move,)

    @staticmethod
    def _store_entry(
        table: TranspositionTable | None,
        key: Hashable | None,
        depth: int,
        score: float,
        bound: BoundType,
        best_move: Move | None,
    ) -> None:
        if table is not None and key is not None:
            table.store(key, TranspositionEntry(depth, score, bound, best_move))

    def _ordered_moves(self, state: GameState, deadline: float | None) -> list[Move]:
        scored: list[CandidateScore] = []
        for move in generate_candidates(state.board, radius=self.radius):
            self._check_deadline(deadline)
            scored.append(
                CandidateScore(
                    move, score_move(state.board, move, state.current_player)
                )
            )
            self._check_deadline(deadline)
        scored.sort(key=lambda candidate: (-candidate.score, candidate.move))
        selected = [candidate.move for candidate in scored[: self.top_k]]
        if not self.use_move_ordering:
            selected.sort()
        return selected

    @staticmethod
    def _terminal_score(result: GameResult, root_player: int, ply: int) -> float | None:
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
        cancellation = _SEARCH_CANCELLATION.get()
        if cancellation is not None and cancellation.is_set():
            raise _SearchTimeout
        if deadline is not None and perf_counter() >= deadline:
            raise _SearchTimeout


__all__ = [
    "_SearchCore",
    "_SearchStats",
    "_SearchTimeout",
    "search_cancellation",
]
