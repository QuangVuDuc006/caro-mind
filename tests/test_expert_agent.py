from math import inf
from threading import Event

import pytest

import ai.minimax_agent as minimax_module
import ai
from ai.expert_agent import ExpertAgent
from ai.minimax_agent import MinimaxAgent
from ai.transposition_table import BoundType, TranspositionEntry, TranspositionTable
from game.game_state import GameResult, GameState


def _play(*moves: tuple[int, int]) -> GameState:
    state = GameState(size=5)
    for move in moves:
        state.make_move(*move)
    return state


def busy_state() -> GameState:
    return _play((2, 2), (2, 3), (3, 2), (1, 1), (3, 3), (1, 3))


def _run_shared_search(
    agent,
    state,
    *,
    depth,
    table,
    pv_hint=(),
    alpha=-inf,
    beta=inf,
    ply=0,
):
    stats = minimax_module._SearchStats()
    root_scores = []
    root_variations = {}
    score, principal_variation = agent._search(
        state,
        depth_remaining=depth,
        root_player=state.current_player,
        ply=ply,
        alpha=alpha,
        beta=beta,
        deadline=None,
        stats=stats,
        root_scores=root_scores,
        root_variations=root_variations,
        table=table,
        pv_hint=pv_hint,
        following_pv=bool(pv_hint),
    )
    return score, principal_variation, tuple(root_scores), stats


def test_ai_package_exports_expert_search_contracts():
    assert ai.ExpertAgent is ExpertAgent
    assert ai.BoundType is BoundType
    assert ai.TranspositionEntry is TranspositionEntry
    assert ai.TranspositionTable is TranspositionTable


def test_iterative_deepening_reports_last_completed_depth():
    decision = ExpertAgent(
        max_depth=3,
        time_limit_seconds=2.0,
        top_k_by_depth={1: 3, 2: 3, 3: 3},
    ).choose_move(busy_state())

    assert decision.metrics.depth == 3
    assert decision.move is not None
    assert decision.principal_variation[0] == decision.move


def test_expert_accepts_explicit_no_deadline_for_deterministic_evaluation():
    agent = ExpertAgent(
        max_depth=2,
        time_limit_seconds=None,
        top_k_by_depth={1: 3, 2: 3},
    )

    decision = agent.choose_move(busy_state())

    assert agent.time_limit_seconds is None
    assert decision.metrics.depth == 2
    assert decision.move is not None


def test_expert_honors_root_top_k_for_remaining_depth():
    decision = ExpertAgent(
        max_depth=2,
        time_limit_seconds=2.0,
        top_k_by_depth={1: 1, 2: 2},
    ).choose_move(busy_state())

    assert decision.metrics.depth == 2
    assert len(decision.candidates) <= 2


def test_non_monotonic_top_k_membership_is_history_independent_with_cache(
    monkeypatch,
):
    def fixed_tree(self, state, deadline):
        coordinates = tuple(move.position for move in state.board.moves)
        if not coordinates:
            return [(0, 0), (0, 1)]
        if coordinates == ((0, 0),):
            return [(1, 0)]
        if coordinates == ((0, 1),):
            return [(1, 1)]
        return []

    def fixed_leaf(board, root_player):
        first_move = board.moves[0].position
        return 10.0 if first_move == (0, 0) else 100.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(minimax_module, "evaluate_board", fixed_leaf)
    agent = ExpertAgent(
        max_depth=2,
        time_limit_seconds=1.0,
        top_k_by_depth={1: 2, 2: 1},
    )
    state = GameState(size=5)
    table = TranspositionTable(20)

    _run_shared_search(agent, state, depth=2, table=table)
    _, cached_pv, cached_scores, cached_stats = _run_shared_search(
        agent,
        state,
        depth=2,
        table=table,
        pv_hint=((0, 1),),
    )
    _, uncached_pv, uncached_scores, _ = _run_shared_search(
        agent,
        state,
        depth=2,
        table=None,
    )

    expected_scores = (minimax_module.CandidateScore((0, 0), 10.0),)
    assert cached_stats.table_hits > 0
    assert cached_scores == uncached_scores == expected_scores
    assert cached_pv == uncached_pv == ((0, 0), (1, 0))


def test_transposition_table_produces_hits_on_repeated_search():
    agent = ExpertAgent(
        max_depth=3,
        time_limit_seconds=2.0,
        top_k_by_depth={1: 2, 2: 2, 3: 2},
    )
    state = busy_state()

    agent.choose_move(state)
    second = agent.choose_move(state)

    assert second.metrics.table_hits > 0
    assert second.metrics.depth == 3


def test_table_is_cleared_when_search_root_changes():
    agent = ExpertAgent(max_depth=1, time_limit_seconds=1.0)
    state = GameState(size=5)
    old_root_key = agent._transposition_key(state, 1)

    first = agent.choose_move(state)
    assert agent.table.get(old_root_key) is not None

    state.make_move(*first.move)
    agent.choose_move(state)

    assert agent.table.get(old_root_key) is None


def test_request_cancellation_clears_expert_table_and_root_state():
    state = busy_state()
    agent = ExpertAgent(max_depth=1, time_limit_seconds=1.0)
    agent.choose_move(state)
    cancellation = Event()
    cancellation.set()
    assert len(agent.table) > 0
    assert agent._table_root is not None

    agent.choose_move_cancellable(state, cancellation)

    assert len(agent.table) == 0
    assert agent._table_root is None


def test_transposition_key_uses_immutable_board_player_and_remaining_depth():
    state = busy_state()
    agent = ExpertAgent(max_depth=2, time_limit_seconds=1.0)

    key = agent._transposition_key(state, 2)

    assert key == (state.board.key(), state.current_player, 2)
    assert hash(key)
    assert key != agent._transposition_key(state, 1)


def test_timeout_publishes_only_last_fully_completed_iteration(monkeypatch):
    agent = ExpertAgent(
        max_depth=3,
        time_limit_seconds=1.0,
        top_k_by_depth={1: 1, 2: 1, 3: 1},
    )
    deadlines: list[float] = []

    def expire_at_second_iteration(deadline):
        assert deadline is not None
        deadlines.append(deadline)
        if len(deadlines) == 6:
            raise minimax_module._SearchTimeout

    monkeypatch.setattr(agent, "_check_deadline", expire_at_second_iteration)

    decision = agent.choose_move(GameState(size=5))

    assert decision.move == (2, 2)
    assert decision.metrics.depth == 1
    assert len(set(deadlines)) == 1


def test_timeout_discards_tempting_partial_deeper_root_result(monkeypatch):
    tempting_evaluations = 0

    def fixed_tree(self, state, deadline):
        coordinates = tuple(move.position for move in state.board.moves)
        if not coordinates:
            return [(0, 0), (0, 1), (0, 2)]
        if len(coordinates) == 1:
            return [(1, coordinates[0][1])]
        return []

    def fixed_leaf(board, root_player):
        nonlocal tempting_evaluations
        coordinates = tuple(move.position for move in board.moves)
        if not coordinates:
            return 0.0
        if len(coordinates) == 1:
            return {(0, 0): 1.0, (0, 1): 10.0, (0, 2): 0.0}[coordinates[0]]
        if coordinates[0] == (0, 1):
            tempting_evaluations += 1
            return 999.0
        return -50.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(minimax_module, "evaluate_board", fixed_leaf)
    schedule = {1: 3, 2: 3}
    state = GameState(size=5)
    completed = ExpertAgent(
        max_depth=1,
        time_limit_seconds=1.0,
        top_k_by_depth=schedule,
    ).choose_move(state)
    agent = ExpertAgent(
        max_depth=2,
        time_limit_seconds=1.0,
        top_k_by_depth=schedule,
    )

    def expire_after_tempting_evaluation(deadline):
        if tempting_evaluations:
            raise minimax_module._SearchTimeout

    monkeypatch.setattr(agent, "_check_deadline", expire_after_tempting_evaluation)

    timed = agent.choose_move(state)

    assert tempting_evaluations == 1
    assert timed.metrics.depth == completed.metrics.depth == 1
    assert timed.move == completed.move
    assert timed.evaluation == completed.evaluation
    assert timed.candidates == completed.candidates
    assert timed.principal_variation == completed.principal_variation


def test_timeout_before_depth_one_returns_legal_coherent_fallback(monkeypatch):
    state = busy_state()
    before = state.snapshot()
    agent = ExpertAgent(max_depth=3, time_limit_seconds=1.0)

    def expire_immediately(deadline):
        raise minimax_module._SearchTimeout

    monkeypatch.setattr(agent, "_check_deadline", expire_immediately)

    decision = agent.choose_move(state)

    assert decision.move is not None
    row, col = decision.move
    assert state.board.in_bounds(row, col)
    assert state.board.cells[row][col] == 0
    assert decision.metrics.depth == 0
    assert decision.candidates == (
        minimax_module.CandidateScore(decision.move, decision.evaluation),
    )
    assert decision.principal_variation == (decision.move,)
    assert state.snapshot() == before


@pytest.mark.parametrize(
    ("bound", "cached_score", "second_leaf_score", "expected_score"),
    [
        (BoundType.LOWER, 10.0, 100.0, 20.0),
        (BoundType.UPPER, 10.0, -100.0, -100.0),
    ],
)
def test_cache_bounds_are_not_treated_as_exact_scores(
    monkeypatch, bound, cached_score, second_leaf_score, expected_score
):
    def fixed_tree(self, state, deadline):
        coordinates = tuple(move.position for move in state.board.moves)
        if not coordinates:
            return [(0, 0)]
        if coordinates == ((0, 0),):
            return [(1, 0), (1, 1)]
        if coordinates == ((0, 0), (1, 0)):
            return [(2, 0)]
        if coordinates == ((0, 0), (1, 1)):
            return [(2, 1)]
        return []

    def fixed_leaf(board, root_player):
        final_move = board.moves[-1].position
        if final_move == (2, 0):
            return 20.0
        if final_move == (2, 1):
            return second_leaf_score
        return 0.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(minimax_module, "evaluate_board", fixed_leaf)
    agent = ExpertAgent(
        max_depth=3,
        time_limit_seconds=2.0,
        top_k_by_depth={1: 2, 2: 2, 3: 2},
    )
    bounded_state = _play((0, 0), (1, 1))
    bounded_key = agent._transposition_key(bounded_state, 1)
    agent.table.store(
        bounded_key,
        TranspositionEntry(1, cached_score, bound, (2, 1)),
    )

    decision = agent.choose_move(GameState(size=5))

    assert decision.evaluation == expected_score
    assert decision.candidates == (
        minimax_module.CandidateScore((0, 0), expected_score),
    )
    assert decision.metrics.table_hits > 0


@pytest.mark.parametrize(
    ("alpha", "beta", "expected_bound"),
    [
        (0.0, 20.0, BoundType.EXACT),
        (0.0, 5.0, BoundType.LOWER),
        (15.0, 20.0, BoundType.UPPER),
    ],
)
def test_finite_window_storage_classifies_against_original_window(
    monkeypatch, alpha, beta, expected_bound
):
    def fixed_tree(self, state, deadline):
        return [(0, 0)] if not state.board.moves else []

    def fixed_leaf(board, root_player):
        return 12.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(minimax_module, "evaluate_board", fixed_leaf)
    agent = ExpertAgent(max_depth=1, time_limit_seconds=1.0)
    state = GameState(size=5)
    table = TranspositionTable(10)
    key = agent._transposition_key(state, 1)

    score, _, _, _ = _run_shared_search(
        agent,
        state,
        depth=1,
        table=table,
        alpha=alpha,
        beta=beta,
        ply=1,
    )

    assert score == 12.0
    assert table.get(key) == TranspositionEntry(1, 12.0, expected_bound, (0, 0))


def test_cache_adjusted_window_still_stores_against_original_window(monkeypatch):
    def fixed_tree(self, state, deadline):
        return [(0, 0)] if not state.board.moves else []

    def fixed_leaf(board, root_player):
        return 12.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(minimax_module, "evaluate_board", fixed_leaf)
    agent = ExpertAgent(max_depth=1, time_limit_seconds=1.0)
    state = GameState(size=5)
    table = TranspositionTable(10)
    key = agent._transposition_key(state, 1)
    table.store(key, TranspositionEntry(1, 12.0, BoundType.UPPER, (0, 0)))

    _run_shared_search(
        agent,
        state,
        depth=1,
        table=table,
        alpha=0.0,
        beta=20.0,
        ply=1,
    )

    assert table.get(key) == TranspositionEntry(1, 12.0, BoundType.EXACT, (0, 0))


def test_cache_bound_cutoff_is_not_published_as_an_exact_root_score(monkeypatch):
    ordered_calls = 0

    def fixed_tree(self, state, deadline):
        nonlocal ordered_calls
        ordered_calls += 1
        return [(0, 0)] if not state.board.moves else []

    def fixed_leaf(board, root_player):
        return 12.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(minimax_module, "evaluate_board", fixed_leaf)
    agent = ExpertAgent(max_depth=1, time_limit_seconds=1.0)
    state = GameState(size=5)
    key = agent._transposition_key(state, 1)
    cutoff_table = TranspositionTable(10)
    cutoff_table.store(key, TranspositionEntry(1, 40.0, BoundType.LOWER, (0, 0)))

    score, _, root_scores, stats = _run_shared_search(
        agent,
        state,
        depth=1,
        table=cutoff_table,
        alpha=0.0,
        beta=30.0,
        ply=1,
    )

    assert score == 40.0
    assert root_scores == ()
    assert stats.table_hits == 1
    assert ordered_calls == 0

    root_table = TranspositionTable(10)
    root_table.store(key, TranspositionEntry(1, 40.0, BoundType.LOWER, (0, 0)))
    root_score, _, root_scores, root_stats = _run_shared_search(
        agent,
        state,
        depth=1,
        table=root_table,
        alpha=0.0,
        beta=30.0,
        ply=0,
    )

    assert root_stats.table_hits == 1
    assert root_score == 12.0
    assert root_scores == (minimax_module.CandidateScore((0, 0), 12.0),)
    assert root_table.get(key).bound is BoundType.EXACT


def test_expert_is_deterministic_and_does_not_mutate_input():
    state = busy_state()
    before = state.snapshot()
    kwargs = {
        "max_depth": 2,
        "time_limit_seconds": 2.0,
        "top_k_by_depth": {1: 3, 2: 3},
    }

    first = ExpertAgent(**kwargs).choose_move(state)
    second = ExpertAgent(**kwargs).choose_move(state)

    assert (first.move, first.evaluation, first.candidates) == (
        second.move,
        second.evaluation,
        second.candidates,
    )
    assert state.snapshot() == before


def test_expert_returns_empty_decision_for_terminal_state():
    state = _play(
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (0, 2),
        (1, 2),
        (0, 3),
        (1, 3),
        (0, 4),
    )
    assert state.result is GameResult.X_WINS

    decision = ExpertAgent(max_depth=2, time_limit_seconds=1.0).choose_move(state)

    assert decision.move is None
    assert decision.candidates == ()
    assert decision.principal_variation == ()
    assert decision.metrics.depth == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_depth": 0}, "max_depth"),
        ({"max_depth": True}, "max_depth"),
        ({"time_limit_seconds": 0}, "time_limit_seconds"),
        ({"time_limit_seconds": float("inf")}, "time_limit_seconds"),
        ({"table_size": 0}, "table_size"),
        ({"table_size": True}, "table_size"),
        ({"top_k_by_depth": {}}, "top_k_by_depth"),
        ({"top_k_by_depth": {0: 2}}, "top_k_by_depth"),
        ({"top_k_by_depth": {True: 2}}, "top_k_by_depth"),
        ({"top_k_by_depth": {1: 0}}, "top_k_by_depth"),
        ({"top_k_by_depth": {1: True}}, "top_k_by_depth"),
    ],
)
def test_expert_rejects_invalid_search_limits(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ExpertAgent(**kwargs)
