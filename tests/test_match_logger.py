import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path

import pytest

from analytics.match_logger import JsonlMatchLogger
from analytics.models import MatchRecord, PlayerDescriptor, PlayerKind
from game.constants import PLAYER_O
from game.game_state import GameResult, GameState
from game.move import Move


GAME_ID = "00000000-0000-4000-8000-000000000001"
SECOND_GAME_ID = "00000000-0000-4000-8000-000000000002"
WINNING_MOVES = (
    (7, 7),
    (0, 0),
    (7, 8),
    (0, 1),
    (7, 9),
    (0, 2),
    (7, 10),
    (0, 3),
    (7, 11),
)


def sample_record(game_id: str = GAME_ID) -> MatchRecord:
    return MatchRecord(
        game_id=game_id,
        completed_at=datetime(2026, 7, 21, 1, 2, 3, tzinfo=UTC),
        board_size=15,
        seed=42,
        player_x=PlayerDescriptor(kind="human", name="Quang"),
        player_o=PlayerDescriptor(kind="ai", name="Expert", agent_name="Alpha-Beta"),
        result="x_wins",
        moves=WINNING_MOVES,
        duration_seconds=82.4,
        ai_nodes=15420,
        ai_think_seconds=12.7,
        ai_max_depth=3,
    )


def test_match_record_serializes_stable_schema():
    payload = sample_record().to_dict()

    assert payload == {
        "schema_version": 1,
        "game_id": GAME_ID,
        "completed_at": "2026-07-21T01:02:03+00:00",
        "board_size": 15,
        "seed": 42,
        "player_x": {"kind": "human", "name": "Quang", "agent_name": None},
        "player_o": {
            "kind": "ai",
            "name": "Expert",
            "agent_name": "Alpha-Beta",
        },
        "result": "x_wins",
        "moves": [list(move) for move in WINNING_MOVES],
        "duration_seconds": 82.4,
        "ai_nodes": 15420,
        "ai_think_seconds": 12.7,
        "ai_max_depth": 3,
    }


def test_match_record_is_frozen_and_generates_uuid_and_utc_timestamp():
    record = MatchRecord(
        board_size=9,
        player_x=PlayerDescriptor(kind="human", name="X"),
        player_o=PlayerDescriptor(kind="human", name="O"),
        result="x_wins",
        moves=(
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
    )

    assert isinstance(record.game_id, str)
    assert record.completed_at.tzinfo is UTC
    assert record.to_dict()["completed_at"].endswith("+00:00")
    with pytest.raises(AttributeError):
        record.board_size = 15


def test_jsonl_logger_appends_utf8_records(tmp_path):
    path = tmp_path / "nested" / "matches.jsonl"
    logger = JsonlMatchLogger(path)

    logger.append(sample_record())
    logger.append(sample_record(game_id=SECOND_GAME_ID))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["game_id"] == SECOND_GAME_ID


def test_jsonl_logger_writes_unicode_without_ascii_escaping(tmp_path):
    path = tmp_path / "matches.jsonl"
    logger = JsonlMatchLogger(path)
    record = replace(
        sample_record(),
        player_x=PlayerDescriptor(kind="human", name="Quang Nguyễn"),
    )

    logger.append(record)

    assert "Quang Nguyễn" in path.read_text(encoding="utf-8")


def test_jsonl_logger_serializes_before_opening_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "matches.jsonl"
    original_bytes = b'{"existing": true}\n'
    path.write_bytes(original_bytes)
    logger = JsonlMatchLogger(path)

    class UnserializableRecord:
        def to_dict(self):
            return {"value": object()}

    def fail_if_opened(*args, **kwargs):
        raise AssertionError("destination must not open before serialization")

    original_open = Path.open
    monkeypatch.setattr(Path, "open", fail_if_opened)

    with pytest.raises(TypeError):
        logger.append(UnserializableRecord())

    monkeypatch.setattr(Path, "open", original_open)
    assert path.read_bytes() == original_bytes


class _IntegerResult(Enum):
    INVALID = 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("result", _IntegerResult.INVALID),
        ("duration_seconds", float("nan")),
        ("duration_seconds", True),
        ("duration_seconds", -0.1),
        ("ai_think_seconds", float("inf")),
        ("ai_think_seconds", True),
        ("ai_think_seconds", -0.1),
        ("ai_nodes", -1),
        ("ai_nodes", True),
        ("ai_max_depth", -1),
        ("ai_max_depth", True),
    ],
)
def test_match_record_rejects_non_json_native_metrics(field, value):
    values = {
        "board_size": 15,
        "player_x": PlayerDescriptor(kind="human", name="X"),
        "player_o": PlayerDescriptor(kind="human", name="O"),
        "result": "x_wins",
        "moves": WINNING_MOVES,
    }
    values[field] = value

    with pytest.raises(ValueError):
        MatchRecord(**values)


@pytest.mark.parametrize(
    "moves",
    [
        ((7.5, 7),),
        (("7", 7),),
        ((True, 7),),
        ((7, 15),),
        ((-1, 7),),
        ([7, 7],),
    ],
)
def test_match_record_rejects_non_coordinate_or_out_of_bounds_moves(moves):
    with pytest.raises(ValueError):
        MatchRecord(
            board_size=15,
            player_x=PlayerDescriptor(kind="human", name="X"),
            player_o=PlayerDescriptor(kind="human", name="O"),
            result="x_wins",
            moves=moves,
        )


def test_match_record_normalizes_game_snapshot_moves():
    state = GameState(size=9)
    for row, column in (
        (4, 0),
        (0, 0),
        (4, 1),
        (0, 1),
        (4, 2),
        (0, 2),
        (4, 3),
        (0, 3),
        (4, 4),
    ):
        state.make_move(row, column)

    record = MatchRecord(
        board_size=state.snapshot().size,
        player_x=PlayerDescriptor(kind="human", name="X"),
        player_o=PlayerDescriptor(kind="human", name="O"),
        result=state.result,
        moves=state.snapshot().moves,
    )

    assert record.moves == tuple(move.position for move in state.snapshot().moves)
    assert record.to_dict()["moves"] == [
        list(move.position) for move in state.snapshot().moves
    ]


@pytest.mark.parametrize("board_size", [None, True, 1.5, -1, 0, 1, 2, 3, 4])
def test_match_record_requires_a_supported_board_size(board_size):
    with pytest.raises(ValueError):
        replace(sample_record(), board_size=board_size)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", ""),
        ("kind", "   "),
        ("kind", "robot"),
        ("kind", 1),
        ("name", ""),
        ("name", "   "),
        ("name", object()),
        ("agent_name", 1),
    ],
)
def test_player_descriptor_rejects_invalid_schema_values(field, value):
    values = {"kind": "human", "name": "Quang", "agent_name": None}
    values[field] = value

    with pytest.raises(ValueError):
        PlayerDescriptor(**values)


@pytest.mark.parametrize("field", ["player_x", "player_o"])
def test_match_record_requires_player_descriptors(field):
    values = {
        "board_size": 15,
        "player_x": PlayerDescriptor(kind="human", name="X"),
        "player_o": PlayerDescriptor(kind="human", name="O"),
        "result": "x_wins",
        "moves": WINNING_MOVES,
    }
    values[field] = object()

    with pytest.raises(ValueError):
        MatchRecord(**values)


def test_match_record_rejects_boolean_seed():
    with pytest.raises(ValueError, match="seed"):
        replace(sample_record(), seed=True)


@pytest.mark.parametrize("seed", [1.5, "42", object()])
def test_match_record_rejects_non_integer_seeds(seed):
    with pytest.raises(ValueError):
        replace(sample_record(), seed=seed)


def test_match_record_rejects_naive_completion_time():
    with pytest.raises(ValueError):
        replace(sample_record(), completed_at=datetime(2026, 7, 21, 1, 2, 3))


def test_match_record_normalizes_offset_completion_time_to_utc():
    record = replace(
        sample_record(),
        completed_at=datetime(
            2026, 7, 21, 8, 2, 3, tzinfo=timezone(timedelta(hours=7))
        ),
    )

    assert record.completed_at == datetime(2026, 7, 21, 1, 2, 3, tzinfo=UTC)
    assert record.to_dict()["completed_at"] == "2026-07-21T01:02:03+00:00"


def test_player_descriptor_normalizes_known_kind_to_enum_without_schema_change():
    player = PlayerDescriptor(kind="human", name="Quang")

    assert player.kind is PlayerKind.HUMAN
    assert player.to_dict() == {
        "kind": "human",
        "name": "Quang",
        "agent_name": None,
    }


@pytest.mark.parametrize("game_id", ["", "first", "not-a-uuid", object()])
def test_match_record_rejects_invalid_uuid(game_id):
    with pytest.raises(ValueError, match="game_id"):
        replace(sample_record(), game_id=game_id)


@pytest.mark.parametrize(
    "result", ["", "unknown", "in_progress", GameResult.IN_PROGRESS]
)
def test_match_record_rejects_unknown_or_nonterminal_result(result):
    with pytest.raises(ValueError, match="result"):
        replace(sample_record(), result=result)


def test_match_record_rejects_duplicate_move():
    with pytest.raises(ValueError, match="move history"):
        replace(sample_record(), moves=((7, 7), (7, 7)))


def test_match_record_rejects_move_with_invalid_player_alternation():
    with pytest.raises(ValueError, match="alternation"):
        replace(sample_record(), moves=(Move(7, 7, PLAYER_O),))


def test_match_record_rejects_move_after_terminal_state():
    with pytest.raises(ValueError, match="terminal"):
        replace(sample_record(), moves=WINNING_MOVES + ((1, 1),))


def test_match_record_rejects_result_replay_mismatch():
    with pytest.raises(ValueError, match="does not match"):
        replace(sample_record(), result=GameResult.O_WINS)
