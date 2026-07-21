import json
import re
import struct
from pathlib import Path

import pytest

from config import DEFAULT_MATCH_LOG_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _strict_loads(document: str):
    def reject_non_finite(value: str):
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(document, parse_constant=reject_non_finite)


def _strict_json(relative_path: str):
    return _strict_loads(
        (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
    )


def test_artifact_parser_rejects_non_finite_constants():
    with pytest.raises(ValueError, match="non-finite JSON constant: NaN"):
        _strict_loads('{"value": NaN}')


def test_checked_in_benchmark_contract():
    report = _strict_json("reports/benchmark.json")

    assert report["schema_version"] == 1
    assert report["report_type"] == "search_benchmark"
    assert report["configuration"]["depth"] == 3
    assert report["correctness"]["moves_match"] is True
    assert report["correctness"]["scores_match"] is True
    assert len(report["positions"]) == 3
    for position in report["positions"]:
        assert position["moves_match"] is True
        assert position["scores_match"] is True
        assert position["minimax"]["move"] == position["alpha_beta"]["move"]
        assert position["minimax"]["score"] == position["alpha_beta"]["score"]
        assert position["alpha_beta"]["nodes"] <= position["minimax"]["nodes"]
        assert "table_hits" in position["minimax"]
        assert "table_hits" in position["alpha_beta"]
    comparisons = report["controlled_comparisons"]
    assert set(comparisons) == {"ordering", "transposition_table"}
    for name, records in comparisons.items():
        assert len(records) == 3
        for record in records:
            assert record["moves_match"] is True
            assert record["scores_match"] is True
            assert record["deadline_seconds"] is None
            assert record["depth"] == 3
            assert record["radius"] == 2
            assert record["top_k"] == 8
            for run_name in record["run_names"]:
                assert set(record[run_name]) == {
                    "move",
                    "score",
                    "nodes",
                    "prunes",
                    "table_hits",
                    "elapsed_seconds",
                }, name


def test_checked_in_evaluation_contract():
    report = _strict_json("reports/evaluation.json")

    assert report["schema_version"] == 1
    assert report["report_type"] == "evaluation"
    assert report["seed"] == 20260720
    assert report["games_requested"] == report["games_played"] == 20
    assert sum(report["result_counts"].values()) == 20
    assert len(report["games"]) == 20
    assert [game["agent_a_player"] for game in report["games"]] == [1, -1] * 10


def test_checked_in_demo_and_readme_release_contract():
    data = (PROJECT_ROOT / "assets/demo.png").read_bytes()

    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    assert struct.unpack(">II", data[16:24]) == (1280, 800)
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    automated_test_claims = {
        int(match.group(1))
        for match in re.finditer(r"\b(\d+) automated tests\b", readme)
    }
    passed_claims = {
        int(match.group(1))
        for match in re.finditer(r"\b(\d+) passed\b", readme)
    }

    assert automated_test_claims == {285}
    assert passed_claims == {285}
    assert "non-time-limited Easy/Medium evaluations" in readme
    assert "move sequences and outcomes are reproducible" in readme
    assert "Hard (2-second) and Expert (3-second) evaluations" in readme
    assert "depth, selected move, and outcome may vary" in readme
    assert "Easy-vs-Medium evidence at seed 20260720 remains reproducible" in readme


def test_default_match_log_is_ignored_runtime_output():
    assert DEFAULT_MATCH_LOG_PATH == "logs/matches.jsonl"
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "logs/*.jsonl" in gitignore.splitlines()
