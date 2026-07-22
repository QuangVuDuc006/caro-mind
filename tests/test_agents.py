import importlib

import ai.heuristic_agent as heuristic_agent
import pytest

from ai.evaluator import score_move
from ai.expert_agent import ExpertAgent
from ai.heuristic_agent import HeuristicAgent
from ai.minimax_agent import MinimaxAgent
from ai.move_generator import generate_candidates
from ai.random_agent import RandomAgent
from game.game_state import GameResult, GameState


def winning_state() -> GameState:
    state = GameState()
    for move in (
        (7, 4),
        (7, 3),
        (7, 5),
        (0, 0),
        (7, 6),
        (0, 2),
        (7, 7),
        (0, 4),
    ):
        state.make_move(*move)
    return state


def blocking_state() -> GameState:
    state = GameState()
    for move in (
        (7, 3),
        (7, 4),
        (0, 0),
        (7, 5),
        (0, 2),
        (7, 6),
        (0, 4),
        (7, 7),
    ):
        state.make_move(*move)
    return state


def won_state() -> GameState:
    state = winning_state()
    state.make_move(7, 8)
    assert state.result is GameResult.X_WINS
    return state


def test_random_agent_is_seed_reproducible():
    state = GameState()
    state.make_move(7, 7)

    first = RandomAgent(seed=42).choose_move(state)
    second = RandomAgent(seed=42).choose_move(state)

    assert first.move == second.move


def test_seeded_random_agent_is_position_derived_not_call_order_derived():
    state = GameState()
    state.make_move(7, 7)
    agent = RandomAgent(seed=1)

    first = agent.choose_move(state)
    repeated = agent.choose_move(state)
    fresh = RandomAgent(seed=1).choose_move(state)

    assert first.move == repeated.move == fresh.move


def test_agent_factory_has_a_low_level_module_and_evaluation_reexport():
    factory = importlib.import_module("ai.factory")
    evaluation = importlib.import_module("analytics.evaluation")

    assert evaluation.create_agent is factory.create_agent
    assert isinstance(factory.create_agent("easy", seed=3), RandomAgent)
    assert isinstance(factory.create_agent("medium", seed=3), HeuristicAgent)
    assert isinstance(factory.create_agent("hard", seed=3), MinimaxAgent)
    assert isinstance(factory.create_agent("expert", seed=3), ExpertAgent)


def test_random_agent_uses_center_opening_and_radius_one_candidates():
    agent = RandomAgent(seed=7)
    assert agent.choose_move(GameState()).move == (7, 7)

    state = GameState()
    state.make_move(7, 7)
    decision = agent.choose_move(state)

    assert decision.move in generate_candidates(state.board, radius=1)


def test_heuristic_takes_immediate_win():
    assert HeuristicAgent().choose_move(winning_state()).move == (7, 8)


def test_heuristic_blocks_immediate_loss():
    assert HeuristicAgent().choose_move(blocking_state()).move == (7, 8)


def test_heuristic_uses_ranked_scores_with_row_major_ties():
    decision = HeuristicAgent().choose_move(GameState())

    assert decision.move == (7, 7)
    assert decision.candidates[0].move == (7, 7)


def test_agents_return_none_for_terminal_state():
    state = won_state()

    assert RandomAgent(seed=1).choose_move(state).move is None
    assert HeuristicAgent().choose_move(state).move is None


def test_agent_decisions_include_candidate_scores_and_zero_depth_metrics():
    state = GameState()
    state.make_move(7, 7)

    for agent in (RandomAgent(seed=3), HeuristicAgent()):
        decision = agent.choose_move(state)
        assert decision.candidates
        assert all(
            candidate.move in generate_candidates(state.board, agent.radius)
            for candidate in decision.candidates
        )
        assert decision.evaluation == score_move(
            state.board, decision.move, state.current_player
        )
        assert decision.metrics.depth == 0
        assert decision.metrics.nodes == 0
        assert decision.metrics.prunes == 0
        assert decision.metrics.table_hits == 0
        assert decision.metrics.elapsed_seconds >= 0.0
        assert decision.principal_variation == (decision.move,)


def test_agents_do_not_mutate_input_state():
    state = blocking_state()
    before = state.snapshot()

    RandomAgent(seed=1).choose_move(state)
    HeuristicAgent().choose_move(state)

    assert state.snapshot() == before


def test_heuristic_win_probe_restores_board_when_rule_check_raises(monkeypatch):
    state = blocking_state()
    board = state.board
    before = (board.key(), board.moves, board.occupied_count)

    def fail_rule_check(board, row, col):
        raise RuntimeError("injected rule failure")

    monkeypatch.setattr(heuristic_agent, "check_win_from", fail_rule_check)

    with pytest.raises(RuntimeError, match="injected rule failure"):
        HeuristicAgent().choose_move(state)

    assert (board.key(), board.moves, board.occupied_count) == before
