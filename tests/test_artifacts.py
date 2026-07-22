import json
import re
import struct
from pathlib import Path

import pytest

from config import DEFAULT_MATCH_LOG_PATH, default_match_log_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _strict_loads(document: str):
    def reject_non_finite(value: str):
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(document, parse_constant=reject_non_finite)


def _strict_json(relative_path: str):
    return _strict_loads((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))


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

    assert report["schema_version"] == 2
    assert report["report_type"] == "evaluation"
    assert report["seed"] == 20260720
    assert report["games_requested"] == report["games_played"] == 20
    assert sum(report["result_counts"].values()) == 20
    assert len(report["games"]) == 20
    assert [game["agent_a_player"] for game in report["games"]] == [1, -1] * 10
    assert report["result_counts"]["move_caps"] == 0
    assert all(game["termination"] == "terminal" for game in report["games"])
    assert all(game["move_cap"] is None for game in report["games"])
    assert all(game["match"]["schema_version"] == 1 for game in report["games"])


def test_checked_in_render_benchmark_evidence_contract():
    baseline = _strict_json("reports/render_benchmark_baseline.json")
    optimized = _strict_json("reports/render_benchmark.json")

    assert baseline["schema_version"] == optimized["schema_version"] == 1
    assert baseline["report_type"] == "pygame_render_benchmark_baseline"
    assert optimized["report_type"] == "pygame_render_benchmark"
    assert (
        baseline["configuration"]
        == optimized["configuration"]
        == {
            "frames": 600,
            "warmup_frames": 100,
        }
    )
    assert baseline["environment"] == optimized["environment"]
    assert "pre-optimization worktree" in baseline["provenance"]
    assert "cannot regenerate" in baseline["provenance"]

    hover = baseline["scenarios"]["hover"]["surface_allocations"]
    assert hover == {
        "per_frame": 3.0,
        "sizes": {"1180x760": 1200, "39x39": 600},
        "total": 1800,
        "window_sized": 1200,
    }
    rgba_bytes_per_frame = 2 * 1180 * 760 * 4 + 39 * 39 * 4
    assert 6.84 < rgba_bytes_per_frame / (1024 * 1024) < 6.86
    assert optimized["scenarios"]["hover"]["surface_allocations"] == {
        "per_frame": 1.0,
        "sizes": {"39x39": 600},
        "total": 600,
        "window_sized": 0,
    }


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
        int(match.group(1)) for match in re.finditer(r"\b(\d+) passed\b", readme)
    }

    assert automated_test_claims == {451}
    assert passed_claims == {451}
    assert "non-time-limited Easy/Medium evaluations" in readme
    assert "move sequences and outcomes are reproducible" in readme
    assert "Hard (2-second) and Expert (3-second) evaluations" in readme
    assert "depth, selected move, and outcome may vary" in readme
    assert "Easy-vs-Medium evidence at seed 20260720 remains reproducible" in readme


def test_default_match_log_uses_a_writable_user_data_directory(tmp_path):
    windows_root = tmp_path / "LocalAppData"
    xdg_root = tmp_path / "xdg"
    override_root = tmp_path / "override"

    assert (
        default_match_log_path({"LOCALAPPDATA": str(windows_root)}, home=tmp_path)
        == windows_root / "CaroMind" / "matches.jsonl"
    )
    assert (
        default_match_log_path({"XDG_DATA_HOME": str(xdg_root)}, home=tmp_path)
        == xdg_root / "caromind" / "matches.jsonl"
    )
    assert (
        default_match_log_path({"CAROMIND_DATA_DIR": str(override_root)}, home=tmp_path)
        == override_root / "matches.jsonl"
    )
    assert DEFAULT_MATCH_LOG_PATH.is_absolute()


@pytest.mark.parametrize(
    "environment",
    [
        {"CAROMIND_DATA_DIR": "relative-data"},
        {"LOCALAPPDATA": "relative-local-app-data"},
        {"XDG_DATA_HOME": "relative-xdg-data"},
    ],
)
def test_match_log_rejects_relative_environment_roots(environment, tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        default_match_log_path(environment, home=tmp_path)
