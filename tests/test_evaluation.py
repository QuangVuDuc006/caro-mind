from time import monotonic

import pytest

from ai.minimax_agent import MinimaxAgent
from ai.models import AIDecision, SearchMetrics
from analytics.evaluation import (
    EvaluationSummary,
    IllegalAgentMoveError,
    create_agent,
    run_evaluation,
    run_match,
)
from config import HARD_TIME_LIMIT_SECONDS
from game.constants import PLAYER_O, PLAYER_X
from game.game_state import GameResult, GameState


class _ScriptedAgent:
    def __init__(self, moves, *, name="scripted", metrics=SearchMetrics()):
        self.moves = tuple(moves)
        self.name = name
        self.metrics = metrics

    def choose_move(self, state):
        move = next(
            move
            for move in self.moves
            if state.board.cells[move[0]][move[1]] == 0
        )
        return AIDecision(
            move=move,
            evaluation=0.0,
            candidates=(),
            metrics=self.metrics,
            principal_variation=(move,),
            agent_name=self.name,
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


def test_scripted_agent_a_wins_as_x_and_o():
    winning_line = [(4, col) for col in range(5)]
    quiet_moves = [(0, 0), (0, 2), (1, 0), (1, 2), (2, 0)]

    as_x = run_match(
        _ScriptedAgent(winning_line, name="agent-a"),
        _ScriptedAgent(quiet_moves, name="agent-b"),
        size=5,
        seed=11,
        move_cap=25,
        agent_a_player=PLAYER_X,
    )
    as_o = run_match(
        _ScriptedAgent(winning_line, name="agent-a"),
        _ScriptedAgent(quiet_moves, name="agent-b"),
        size=5,
        seed=12,
        move_cap=25,
        agent_a_player=PLAYER_O,
    )
    summary = EvaluationSummary(
        agent_a="scripted-a",
        agent_b="scripted-b",
        games_requested=2,
        size=5,
        seed=11,
        move_cap=25,
        games=(as_x, as_o),
    )

    assert as_x.record.result == GameResult.X_WINS.value
    assert as_o.record.result == GameResult.O_WINS.value
    assert summary.result_counts == {"wins": 2, "draws": 0, "losses": 0}


def test_move_cap_records_a_draw_before_the_board_is_terminal():
    game = run_match(
        _ScriptedAgent([(0, 0)]),
        _ScriptedAgent([(4, 4)]),
        size=5,
        seed=21,
        move_cap=2,
    )

    assert game.record.result == GameResult.DRAW.value
    assert game.record.moves == ((0, 0), (4, 4))


def test_decision_metric_averages_use_every_recorded_decision_exactly():
    game = run_match(
        _ScriptedAgent(
            [(0, 0)],
            metrics=SearchMetrics(depth=2, nodes=10, elapsed_seconds=0.25),
        ),
        _ScriptedAgent(
            [(4, 4)],
            metrics=SearchMetrics(depth=4, nodes=20, elapsed_seconds=0.75),
        ),
        size=5,
        seed=31,
        move_cap=2,
    )
    summary = EvaluationSummary(
        agent_a="scripted-a",
        agent_b="scripted-b",
        games_requested=1,
        size=5,
        seed=31,
        move_cap=2,
        games=(game,),
    )

    assert game.decision_count == 2
    assert summary.average_move_seconds == 0.5
    assert summary.average_nodes_per_move == 15
    assert summary.average_depth == 3


def test_agent_factory_rejects_unknown_specification():
    with pytest.raises(ValueError, match="unknown agent"):
        create_agent("clever", seed=1)


def test_shared_factory_configures_hard_with_desktop_deadline():
    agent = create_agent("hard", seed=1)

    assert isinstance(agent, MinimaxAgent)
    assert agent.time_limit_seconds == HARD_TIME_LIMIT_SECONDS == 2.0


def test_dense_supported_hard_search_returns_inside_broad_deadline_margin():
    state = GameState(size=15)
    for row in range(state.board.size):
        for column in range(state.board.size):
            if state.board.occupied_count == 30:
                break
            state.make_move(row, column)
            if state.result is not GameResult.IN_PROGRESS:
                state.undo_move()
        if state.board.occupied_count == 30:
            break
    assert state.board.occupied_count == 30

    started = monotonic()
    decision = create_agent("hard", seed=1).choose_move(state)
    elapsed = monotonic() - started

    assert decision.move is not None
    assert elapsed < HARD_TIME_LIMIT_SECONDS + 1.5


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
