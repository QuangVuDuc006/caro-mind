from typing import Any

import pytest

from ai.models import AIDecision, CandidateScore, SearchMetrics
from game.game_state import GameState
from ui.decision_contract import validate_decision_payload


def _decision(move: tuple[int, int] = (7, 7)) -> AIDecision:
    return AIDecision(
        move=move,
        evaluation=7.5,
        candidates=(CandidateScore(move, 7.5),),
        metrics=SearchMetrics(
            depth=2,
            nodes=11,
            prunes=3,
            table_hits=1,
            elapsed_seconds=0.01,
        ),
        principal_variation=(move,),
        agent_name="test-ai",
    )


def test_valid_decision_returns_selected_move_without_mutating_state():
    state = GameState()
    before = state.snapshot()

    assert validate_decision_payload(_decision(), state) == (7, 7)
    assert state.snapshot() == before


def test_decision_contract_rejects_the_wrong_payload_type():
    state = GameState()
    invalid: Any = object()

    with pytest.raises(ValueError, match="AI must return an AIDecision"):
        validate_decision_payload(invalid, state)


def test_decision_contract_checks_board_aware_candidates_without_mutation():
    state = GameState()
    state.make_move(7, 7)
    before = state.snapshot()
    decision = AIDecision(
        move=(7, 8),
        evaluation=7.5,
        candidates=(
            CandidateScore((7, 8), 7.5),
            CandidateScore((7, 7), 6.0),
        ),
        metrics=SearchMetrics(depth=2, nodes=11, prunes=3, table_hits=1),
        principal_variation=((7, 8),),
        agent_name="test-ai",
    )

    with pytest.raises(ValueError, match="AI candidate move is occupied"):
        validate_decision_payload(decision, state)

    assert state.snapshot() == before
