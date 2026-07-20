import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from analytics.match_logger import JsonlMatchLogger
from analytics.models import MatchRecord, PlayerDescriptor


def sample_record(game_id: str = "first") -> MatchRecord:
    return MatchRecord(
        game_id=game_id,
        completed_at=datetime(2026, 7, 21, 1, 2, 3, tzinfo=UTC),
        board_size=15,
        seed=42,
        player_x=PlayerDescriptor(kind="human", name="Quang"),
        player_o=PlayerDescriptor(
            kind="ai", name="Expert", agent_name="Alpha-Beta"
        ),
        result="x_wins",
        moves=((7, 7), (7, 8)),
        duration_seconds=82.4,
        ai_nodes=15420,
        ai_think_seconds=12.7,
        ai_max_depth=3,
    )


def test_match_record_serializes_stable_schema():
    payload = sample_record().to_dict()

    assert payload == {
        "schema_version": 1,
        "game_id": "first",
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
        "moves": [[7, 7], [7, 8]],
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
        result="draw",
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
    logger.append(sample_record(game_id="second"))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["game_id"] == "second"


def test_jsonl_logger_writes_unicode_without_ascii_escaping(tmp_path):
    path = tmp_path / "matches.jsonl"
    logger = JsonlMatchLogger(path)
    record = replace(
        sample_record(),
        player_x=PlayerDescriptor(kind="human", name="Quang Nguyễn"),
    )

    logger.append(record)

    assert "Quang Nguyễn" in path.read_text(encoding="utf-8")
