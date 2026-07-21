from dataclasses import FrozenInstanceError

import pytest

from ai.base_agent import BaseAgent
from ai.models import AIDecision, CandidateScore, SearchMetrics
from ai.move_generator import generate_candidates
from game.board import Board
from game.constants import PLAYER_X
from game.game_state import GameState


def test_empty_board_generates_center_only():
    assert generate_candidates(Board(15), radius=1) == [(7, 7)]


def test_candidates_are_empty_in_bounds_unique_and_sorted():
    board = Board(15)
    board.make_move(0, 0, PLAYER_X)

    moves = generate_candidates(board, radius=2)

    assert moves == sorted(set(moves))
    assert (0, 0) not in moves
    assert all(0 <= row < 15 and 0 <= col < 15 for row, col in moves)


def test_radius_one_excludes_distance_two():
    board = Board(15)
    board.make_move(7, 7, PLAYER_X)

    assert (9, 7) not in generate_candidates(board, radius=1)
    assert (9, 7) in generate_candidates(board, radius=2)


def test_no_nearby_candidates_fall_back_to_all_legal_empty_cells():
    board = Board(5)
    for row in range(5):
        for col in range(5):
            if (row, col) != (4, 4):
                board.make_move(row, col, PLAYER_X)

    assert generate_candidates(board, radius=1) == [(4, 4)]


def test_zero_radius_exercises_the_all_legal_fallback():
    board = Board(5)
    board.make_move(2, 2, PLAYER_X)

    candidates = generate_candidates(board, radius=0)

    assert candidates == [
        (row, col)
        for row, cells in enumerate(board.cells)
        for col, cell in enumerate(cells)
        if cell == 0
    ]


def test_negative_radius_is_rejected():
    with pytest.raises(ValueError, match="radius must be a non-negative integer"):
        generate_candidates(Board(5), radius=-1)


def test_decision_records_are_immutable_and_have_stable_defaults():
    metrics = SearchMetrics()
    decision = AIDecision(
        move=(7, 7),
        evaluation=12.5,
        candidates=(CandidateScore((7, 7), 12.5),),
        metrics=metrics,
        principal_variation=((7, 7),),
        agent_name="test-agent",
    )

    assert metrics == SearchMetrics()
    assert decision.candidates[0] == CandidateScore((7, 7), 12.5)
    with pytest.raises(FrozenInstanceError):
        decision.evaluation = 0.0


def test_base_agent_declares_game_state_decision_interface():
    class FixedAgent(BaseAgent):
        def choose_move(self, state: GameState) -> AIDecision:
            return AIDecision(
                move=None,
                evaluation=0.0,
                candidates=(),
                metrics=SearchMetrics(),
                principal_variation=(),
                agent_name="fixed",
            )

    assert FixedAgent().choose_move(GameState()).agent_name == "fixed"
