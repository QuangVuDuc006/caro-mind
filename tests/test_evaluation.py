import json
from pathlib import Path
from time import monotonic

import pytest

from ai.minimax_agent import MinimaxAgent
from ai.models import AIDecision, SearchMetrics
import analytics.evaluation as evaluation_module
from analytics.evaluation import (
    EvaluationTermination,
    EvaluationSummary,
    IllegalAgentMoveError,
    MoveCapRecord,
    create_agent,
    run_evaluation,
    run_match,
)
from analytics.models import MatchRecord, PlayerDescriptor
from config import HARD_TIME_LIMIT_SECONDS
from game.constants import PLAYER_O, PLAYER_X
from game.game_state import GameResult, GameState
from game.move import Move


class _ScriptedAgent:
    def __init__(self, moves, *, name="scripted", metrics=SearchMetrics()):
        self.moves = tuple(moves)
        self.name = name
        self.metrics = metrics

    def choose_move(self, state):
        move = next(
            move for move in self.moves if state.board.cells[move[0]][move[1]] == 0
        )
        return AIDecision(
            move=move,
            evaluation=0.0,
            candidates=(),
            metrics=self.metrics,
            principal_variation=(move,),
            agent_name=self.name,
        )


def _move_cap_record(**overrides):
    values = {
        "board_size": 5,
        "seed": 7,
        "move_cap": 2,
        "player_x": PlayerDescriptor(kind="ai", name="A", agent_name="Scripted"),
        "player_o": PlayerDescriptor(kind="ai", name="B", agent_name="Scripted"),
        "moves": ((0, 0), (4, 4)),
        "duration_seconds": 0.5,
        "ai_nodes": 12,
        "ai_think_seconds": 0.25,
        "ai_max_depth": 2,
    }
    values.update(overrides)
    return MoveCapRecord(**values)


def test_move_cap_record_normalizes_a_legal_in_progress_replay():
    record = _move_cap_record(moves=(Move(0, 0, PLAYER_X), Move(4, 4, PLAYER_O)))

    assert record.moves == ((0, 0), (4, 4))
    assert record.termination is EvaluationTermination.MOVE_CAP


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"board_size": 4}, "board_size"),
        ({"board_size": True}, "board_size"),
        ({"seed": True}, "seed"),
        ({"move_cap": 0}, "move_cap"),
        ({"move_cap": True}, "move_cap"),
        ({"player_x": object()}, "player_x"),
        ({"player_o": object()}, "player_o"),
        ({"duration_seconds": float("nan")}, "duration_seconds"),
        ({"duration_seconds": True}, "duration_seconds"),
        ({"duration_seconds": -0.1}, "duration_seconds"),
        ({"ai_think_seconds": float("inf")}, "ai_think_seconds"),
        ({"ai_nodes": -1}, "ai_nodes"),
        ({"ai_nodes": True}, "ai_nodes"),
        ({"ai_max_depth": -1}, "ai_max_depth"),
    ],
)
def test_move_cap_record_rejects_invalid_scalar_contract(overrides, message):
    with pytest.raises(ValueError, match=message):
        _move_cap_record(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"moves": ((0, 0), (0, 0))}, "move history"),
        ({"moves": ((0, 0), (5, 0))}, "within board_size"),
        (
            {"moves": (Move(0, 0, PLAYER_O), Move(4, 4, PLAYER_X))},
            "alternation",
        ),
        ({"move_cap": 3}, "exactly move_cap"),
        (
            {
                "move_cap": 9,
                "moves": (
                    (4, 0),
                    (0, 0),
                    (4, 1),
                    (0, 1),
                    (4, 2),
                    (0, 2),
                    (4, 3),
                    (0, 3),
                    (4, 4),
                ),
            },
            "in progress",
        ),
        (
            {
                "move_cap": 10,
                "moves": (
                    (4, 0),
                    (0, 0),
                    (4, 1),
                    (0, 1),
                    (4, 2),
                    (0, 2),
                    (4, 3),
                    (0, 3),
                    (4, 4),
                    (2, 2),
                ),
            },
            "terminal",
        ),
    ],
)
def test_move_cap_record_rejects_invalid_or_terminal_replay(overrides, message):
    with pytest.raises(ValueError, match=message):
        _move_cap_record(**overrides)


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
    assert summary.wins + summary.draws + summary.losses + summary.move_caps == 3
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
    assert summary.result_counts == {
        "wins": 2,
        "draws": 0,
        "losses": 0,
        "move_caps": 0,
    }


def test_move_cap_is_explicit_and_does_not_fabricate_a_match_draw():
    game = run_match(
        _ScriptedAgent([(0, 0)]),
        _ScriptedAgent([(4, 4)]),
        size=5,
        seed=21,
        move_cap=2,
    )

    assert game.termination is EvaluationTermination.MOVE_CAP
    assert not isinstance(game.record, MatchRecord)
    assert game.record.moves == ((0, 0), (4, 4))
    payload = game.to_dict()
    assert payload["match"] is None
    assert payload["move_cap"]["termination"] == "move_cap"
    assert "result" not in payload["move_cap"]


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


def test_evaluation_report_failure_before_replace_preserves_destination_and_cleans_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "evaluation.json"
    original_bytes = b'{"existing": true}\n'
    destination.write_bytes(original_bytes)
    replace_called = False

    def fail_fsync(file_descriptor):
        raise OSError("forced pre-replace failure")

    def record_replace(source, target):
        nonlocal replace_called
        replace_called = True

    monkeypatch.setattr(evaluation_module.os, "fsync", fail_fsync)
    monkeypatch.setattr(evaluation_module.os, "replace", record_replace)

    with pytest.raises(OSError, match="forced pre-replace failure"):
        evaluation_module._write_json(destination, {"schema_version": 1})

    assert replace_called is False
    assert destination.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [destination]


def test_evaluation_report_replaces_from_same_directory(tmp_path, monkeypatch):
    destination = tmp_path / "nested" / "evaluation.json"
    original_replace = evaluation_module.os.replace
    replace_paths = []

    def record_replace(source, target):
        replace_paths.append((Path(source), Path(target)))
        original_replace(source, target)

    monkeypatch.setattr(evaluation_module.os, "replace", record_replace)

    evaluation_module._write_json(destination, {"schema_version": 2})

    source, target = replace_paths.pop()
    assert source.parent == destination.parent
    assert target == destination
    assert json.loads(destination.read_text(encoding="utf-8")) == {"schema_version": 2}
    assert list(destination.parent.iterdir()) == [destination]


def test_evaluation_report_replace_failure_preserves_destination_and_cleans_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "evaluation.json"
    original_bytes = b'{"existing": true}\n'
    destination.write_bytes(original_bytes)
    replacement_source = None

    def fail_replace(source, target):
        nonlocal replacement_source
        replacement_source = Path(source)
        assert replacement_source.parent == destination.parent
        assert Path(target) == destination
        raise OSError("forced replace failure")

    monkeypatch.setattr(evaluation_module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="forced replace failure"):
        evaluation_module._write_json(destination, {"schema_version": 2})

    assert replacement_source is not None
    assert not replacement_source.exists()
    assert destination.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [destination]
