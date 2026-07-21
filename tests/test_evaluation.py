import pytest

from ai.models import AIDecision, SearchMetrics
from analytics.evaluation import (
    IllegalAgentMoveError,
    create_agent,
    run_evaluation,
    run_match,
)


def test_seeded_evaluation_is_reproducible():
    first = run_evaluation("easy", "medium", games=4, size=9, seed=123, move_cap=81)
    second = run_evaluation("easy", "medium", games=4, size=9, seed=123, move_cap=81)

    assert first.result_counts == second.result_counts
    assert first.move_sequences == second.move_sequences


def test_evaluation_alternates_sides_and_derives_game_seeds():
    summary = run_evaluation("easy", "medium", games=4, size=9, seed=8, move_cap=20)

    assert [game.agent_a_player for game in summary.games] == [1, -1, 1, -1]
    assert [game.record.seed for game in summary.games] == [8, 1017, 2026, 3035]


def test_evaluation_accounts_for_every_requested_game():
    summary = run_evaluation("easy", "medium", games=3, size=5, seed=9, move_cap=1)
    payload = summary.to_dict()

    assert summary.games_played == 3
    assert summary.wins + summary.draws + summary.losses == 3
    assert sum(summary.result_counts.values()) == 3
    assert payload["games_played"] == 3
    assert payload["averages"].keys() == {
        "move_seconds",
        "nodes_per_move",
        "depth",
    }


def test_agent_factory_rejects_unknown_specification():
    with pytest.raises(ValueError, match="unknown agent"):
        create_agent("clever", seed=1)


class _OutOfBoundsAgent:
    def choose_move(self, state):
        return AIDecision(
            move=(state.board.size, 0),
            evaluation=0.0,
            candidates=(),
            metrics=SearchMetrics(),
            principal_variation=(),
            agent_name="Broken",
        )


def test_match_rejects_an_illegal_agent_move():
    with pytest.raises(IllegalAgentMoveError, match="out of bounds"):
        run_match(
            _OutOfBoundsAgent(),
            create_agent("medium", seed=4),
            size=5,
            seed=4,
            move_cap=5,
        )


def test_match_rejects_boolean_side_assignment():
    with pytest.raises(ValueError, match="agent_a_player"):
        run_match(
            create_agent("easy", seed=4),
            create_agent("medium", seed=4),
            size=5,
            seed=4,
            move_cap=1,
            agent_a_player=True,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"games": 0}, "games"),
        ({"size": 4}, "size"),
        ({"seed": True}, "seed"),
        ({"move_cap": 0}, "move_cap"),
    ],
)
def test_evaluation_rejects_invalid_limits(kwargs, message):
    defaults = {"games": 1, "size": 5, "seed": 1, "move_cap": 25}
    defaults.update(kwargs)

    with pytest.raises(ValueError, match=message):
        run_evaluation("easy", "medium", **defaults)
