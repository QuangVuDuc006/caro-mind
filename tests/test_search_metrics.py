import ai.minimax_agent as minimax_module
import ai._search_core as search_core_module
from ai._search_core import _SearchTimeout
from ai.minimax_agent import MinimaxAgent
from game.game_state import GameState

from test_minimax import comparison_state


def test_alpha_beta_records_completed_depth_nodes_and_real_prunes():
    decision = MinimaxAgent(
        depth=3,
        use_alpha_beta=True,
        top_k=6,
        time_limit_seconds=None,
    ).choose_move(comparison_state())

    assert decision.metrics.nodes > 0
    assert decision.metrics.prunes > 0
    assert decision.metrics.depth == 3


def test_prune_metric_counts_only_cutoffs_that_skip_a_sibling(monkeypatch):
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
        return 10.0 if board.moves[0].position == (0, 0) else 5.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(search_core_module, "evaluate_board", fixed_leaf)

    decision = MinimaxAgent(
        depth=2,
        use_alpha_beta=True,
        top_k=2,
        time_limit_seconds=None,
    ).choose_move(GameState(size=5))

    assert decision.metrics.prunes == 0


def test_final_sibling_cutoff_is_not_counted_but_a_skipped_sibling_is(monkeypatch):
    include_skipped_sibling = False

    def fixed_tree(self, state, deadline):
        coordinates = tuple(move.position for move in state.board.moves)
        if not coordinates:
            return [(0, 0)]
        if coordinates == ((0, 0),):
            return [(1, 0), (1, 1)]
        if coordinates == ((0, 0), (1, 0)):
            return [(2, 0)]
        if coordinates == ((0, 0), (1, 1)):
            moves = [(2, 1), (2, 2)]
            if include_skipped_sibling:
                moves.append((2, 3))
            return moves
        return []

    def fixed_leaf(board, root_player):
        return {
            (2, 0): 10.0,
            (2, 1): 5.0,
            (2, 2): 12.0,
            (2, 3): 100.0,
        }[board.moves[-1].position]

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(search_core_module, "evaluate_board", fixed_leaf)
    agent = MinimaxAgent(depth=3, use_alpha_beta=True, top_k=4)

    final_sibling = agent.choose_move(GameState(size=5))
    include_skipped_sibling = True
    skipped_sibling = agent.choose_move(GameState(size=5))

    assert final_sibling.metrics.prunes == 0
    assert skipped_sibling.metrics.prunes == 1


def test_alpha_beta_publishes_exact_root_scores_not_cutoff_bounds(monkeypatch):
    def fixed_tree(self, state, deadline):
        coordinates = tuple(move.position for move in state.board.moves)
        if not coordinates:
            return [(0, 0), (0, 1)]
        if coordinates == ((0, 0),):
            return [(1, 0)]
        if coordinates == ((0, 1),):
            return [(1, 1), (1, 2)]
        return []

    def fixed_leaf(board, root_player):
        coordinates = tuple(move.position for move in board.moves)
        if coordinates[0] == (0, 0):
            return 10.0
        return 5.0 if coordinates[-1] == (1, 1) else -100.0

    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(search_core_module, "evaluate_board", fixed_leaf)

    state = GameState(size=5)
    plain = MinimaxAgent(depth=2, use_alpha_beta=False, top_k=2).choose_move(state)
    pruned = MinimaxAgent(depth=2, use_alpha_beta=True, top_k=2).choose_move(state)

    assert pruned.move == plain.move == (0, 0)
    assert pruned.evaluation == plain.evaluation == 10.0
    assert (
        pruned.candidates
        == plain.candidates
        == (
            minimax_module.CandidateScore((0, 0), 10.0),
            minimax_module.CandidateScore((0, 1), -100.0),
        )
    )


def test_root_metrics_retain_ranked_candidates_and_principal_variation():
    decision = MinimaxAgent(
        depth=3,
        use_alpha_beta=True,
        top_k=5,
        time_limit_seconds=None,
    ).choose_move(comparison_state())

    assert 1 <= len(decision.candidates) <= 5
    assert decision.candidates[0].move == decision.move
    assert decision.candidates[0].score == decision.evaluation
    assert decision.principal_variation[0] == decision.move
    assert 1 <= len(decision.principal_variation) <= 3
    assert decision.metrics.elapsed_seconds >= 0.0


def test_timeout_keeps_the_principal_variation_of_a_completed_root(monkeypatch):
    def fixed_tree(self, state, deadline):
        coordinates = tuple(move.position for move in state.board.moves)
        if not coordinates:
            return [(0, 0), (0, 1)]
        if coordinates == ((0, 0),):
            return [(1, 0)]
        if coordinates == ((0, 1),):
            return [(1, 1)]
        return []

    checks = 0

    def expire_before_second_root(deadline):
        nonlocal checks
        checks += 1
        if checks == 6:
            raise _SearchTimeout

    agent = MinimaxAgent(depth=2, top_k=2, time_limit_seconds=1.0)
    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_tree)
    monkeypatch.setattr(agent, "_check_deadline", expire_before_second_root)

    decision = agent.choose_move(GameState(size=5))

    assert decision.move == (0, 0)
    assert decision.principal_variation == ((0, 0), (1, 0))
    assert decision.metrics.depth == 0


def test_early_timeout_restores_private_copy_and_returns_coherent_fallback(
    monkeypatch,
):
    state = GameState(size=5)
    before = state.snapshot()
    original_copy = state.copy
    captured_copies = []

    def capture_copy():
        clone = original_copy()
        captured_copies.append(clone)
        return clone

    checks = 0

    def expire_inside_first_root(deadline):
        nonlocal checks
        checks += 1
        if checks == 3:
            raise _SearchTimeout

    def fixed_root(self, search_state, deadline):
        return [(0, 0)]

    agent = MinimaxAgent(depth=2, top_k=2, time_limit_seconds=1.0)
    monkeypatch.setattr(state, "copy", capture_copy)
    monkeypatch.setattr(MinimaxAgent, "_ordered_moves", fixed_root)
    monkeypatch.setattr(agent, "_check_deadline", expire_inside_first_root)

    fallback_score = minimax_module.score_move(
        state.board, (2, 2), state.current_player
    )
    decision = agent.choose_move(state)

    assert decision.move == (2, 2)
    assert decision.evaluation == fallback_score
    assert decision.metrics.depth == 0
    assert decision.candidates == (
        minimax_module.CandidateScore(decision.move, decision.evaluation),
    )
    assert decision.principal_variation == (decision.move,)
    assert state.snapshot() == before
    assert captured_copies[0].snapshot() == before


def test_deadline_returns_a_legal_fallback_quickly():
    state = comparison_state()

    decision = MinimaxAgent(
        depth=7,
        top_k=12,
        time_limit_seconds=0.001,
    ).choose_move(state)

    assert decision.move is not None
    row, col = decision.move
    assert state.board.in_bounds(row, col)
    assert state.board.cells[row][col] == 0
    assert decision.metrics.depth in (0, 7)
    assert decision.metrics.elapsed_seconds < 0.5
