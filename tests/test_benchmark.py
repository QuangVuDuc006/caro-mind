import json
from pathlib import Path
import subprocess
import sys

import pytest

from ai.models import AIDecision, SearchMetrics
import analytics.benchmark as benchmark_module
from analytics.benchmark import (
    SearchMismatchError,
    benchmark_position,
    benchmark_search_optimizations,
    main,
    run_benchmarks,
    standard_positions,
)
from game.game_state import GameResult


def test_alpha_beta_matches_minimax_and_visits_no_more_nodes():
    result = benchmark_position(standard_positions()[0], depth=3)

    assert result.minimax_move == result.alpha_beta_move
    assert result.minimax_score == result.alpha_beta_score
    assert result.alpha_beta_nodes <= result.minimax_nodes


def test_benchmark_json_has_reduction_metrics():
    result = benchmark_position(standard_positions()[1], depth=2)
    payload = result.to_dict()

    assert "node_reduction_percent" in payload
    assert payload["depth"] == 2
    assert payload["minimax"]["move"] == payload["alpha_beta"]["move"]


def test_standard_positions_cover_legal_attack_defense_and_midgame_cases():
    positions = standard_positions()

    assert [position.name for position in positions] == [
        "immediate_attack",
        "forced_defense",
        "midgame_branching",
    ]
    for position in positions:
        state = position.create_state()
        assert state.result is GameResult.IN_PROGRESS
        assert len(state.board.moves) == len(position.moves)


def test_tactical_positions_represent_a_real_win_and_a_real_block():
    attack, defense, _ = standard_positions()
    attack_result = benchmark_position(attack, depth=2)
    defense_result = benchmark_position(defense, depth=2)

    attack_state = attack.create_state()
    attack_state.make_move(*attack_result.alpha_beta_move)

    assert attack_state.result is GameResult.X_WINS
    assert defense_result.alpha_beta_move == (4, 4)


def test_run_benchmarks_accounts_for_every_fixed_position():
    results = run_benchmarks(depth=1)

    assert len(results) == len(standard_positions()) == 3
    assert all(result.minimax_move == result.alpha_beta_move for result in results)
    assert all(result.minimax_score == result.alpha_beta_score for result in results)


def test_run_benchmarks_defaults_to_the_configured_search_depth():
    results = run_benchmarks()

    assert len(results) == 3
    assert {result.depth for result in results} == {3}


def test_controlled_optimization_benchmarks_are_populated_and_equivalent():
    comparisons = benchmark_search_optimizations(
        standard_positions()[2], depth=3, radius=2, top_k=8
    )

    assert set(comparisons) == {"ordering", "transposition_table"}
    ordering = comparisons["ordering"]
    cache = comparisons["transposition_table"]
    assert ordering["unordered"]["move"] == ordering["tactical"]["move"]
    assert ordering["unordered"]["score"] == ordering["tactical"]["score"]
    assert cache["cache_off"]["move"] == cache["cache_on"]["move"]
    assert cache["cache_off"]["score"] == cache["cache_on"]["score"]
    for comparison in comparisons.values():
        assert comparison["moves_match"] is True
        assert comparison["scores_match"] is True
        for run_name in comparison["run_names"]:
            assert set(comparison[run_name]) == {
                "move",
                "score",
                "nodes",
                "prunes",
                "table_hits",
                "elapsed_seconds",
            }


def test_forced_move_and_score_mismatch_raises_search_mismatch(monkeypatch):
    class MismatchingAgent:
        def __init__(self, *, use_alpha_beta, **kwargs):
            self.use_alpha_beta = use_alpha_beta

        def choose_move(self, state):
            move = (4, 1) if self.use_alpha_beta else (4, 6)
            score = 2.0 if self.use_alpha_beta else 1.0
            return AIDecision(
                move=move,
                evaluation=score,
                candidates=(),
                metrics=SearchMetrics(nodes=1),
                principal_variation=(move,),
                agent_name="forced-mismatch",
            )

    monkeypatch.setattr(benchmark_module, "MinimaxAgent", MismatchingAgent)

    with pytest.raises(SearchMismatchError, match="Minimax returned"):
        benchmark_position(standard_positions()[0], depth=1)


def test_benchmark_cli_mismatch_returns_nonzero_without_success_json(
    monkeypatch, capsys
):
    def forced_mismatch(**kwargs):
        raise SearchMismatchError("forced mismatch")

    monkeypatch.setattr(benchmark_module, "run_benchmarks", forced_mismatch)

    assert main(["--depth", "1"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "benchmark failed: forced mismatch" in captured.err


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"depth": 0}, "depth"),
        ({"radius": 0}, "radius"),
        ({"top_k": True}, "top_k"),
    ],
)
def test_benchmark_rejects_invalid_search_configuration(kwargs, message):
    defaults = {"depth": 1, "radius": 2, "top_k": 8}
    defaults.update(kwargs)

    with pytest.raises(ValueError, match=message):
        benchmark_position(standard_positions()[0], **defaults)


def test_benchmark_cli_emits_json_and_writes_the_same_report(tmp_path, capsys):
    output = tmp_path / "benchmark.json"

    assert main(["--depth", "1", "--output", str(output)]) == 0
    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out)

    assert stdout_payload == json.loads(output.read_text(encoding="utf-8"))
    assert len(stdout_payload["positions"]) == 3
    assert len(stdout_payload["controlled_comparisons"]["ordering"]) == 3
    assert len(stdout_payload["controlled_comparisons"]["transposition_table"]) == 3
    assert "node reduction" in captured.err.lower()
    assert "ordering" in captured.err.lower()
    assert "transposition table" in captured.err.lower()


def test_benchmark_report_failure_before_replace_preserves_destination_and_cleans_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "benchmark.json"
    original_bytes = b'{"existing": true}\n'
    destination.write_bytes(original_bytes)
    replace_called = False

    def fail_fsync(file_descriptor):
        raise OSError("forced pre-replace failure")

    def record_replace(source, target):
        nonlocal replace_called
        replace_called = True

    monkeypatch.setattr(benchmark_module.os, "fsync", fail_fsync)
    monkeypatch.setattr(benchmark_module.os, "replace", record_replace)

    with pytest.raises(OSError, match="forced pre-replace failure"):
        benchmark_module._write_json(destination, {"schema_version": 1})

    assert replace_called is False
    assert destination.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [destination]


def test_benchmark_report_replaces_from_same_directory(tmp_path, monkeypatch):
    destination = tmp_path / "nested" / "benchmark.json"
    original_replace = benchmark_module.os.replace
    replace_paths = []

    def record_replace(source, target):
        replace_paths.append((Path(source), Path(target)))
        original_replace(source, target)

    monkeypatch.setattr(benchmark_module.os, "replace", record_replace)

    benchmark_module._write_json(destination, {"schema_version": 1})

    source, target = replace_paths.pop()
    assert source.parent == destination.parent
    assert target == destination
    assert json.loads(destination.read_text(encoding="utf-8")) == {"schema_version": 1}
    assert list(destination.parent.iterdir()) == [destination]


def test_benchmark_report_replace_failure_preserves_destination_and_cleans_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "benchmark.json"
    original_bytes = b'{"existing": true}\n'
    destination.write_bytes(original_bytes)
    replacement_source = None

    def fail_replace(source, target):
        nonlocal replacement_source
        replacement_source = Path(source)
        assert replacement_source.parent == destination.parent
        assert Path(target) == destination
        raise OSError("forced replace failure")

    monkeypatch.setattr(benchmark_module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="forced replace failure"):
        benchmark_module._write_json(destination, {"schema_version": 1})

    assert replacement_source is not None
    assert not replacement_source.exists()
    assert destination.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(
    ("module", "arguments", "schema_version"),
    [
        (
            "analytics.evaluation",
            [
                "--agent-a",
                "easy",
                "--agent-b",
                "medium",
                "--games",
                "1",
                "--size",
                "5",
                "--seed",
                "7",
                "--move-cap",
                "1",
            ],
            2,
        ),
        ("analytics.benchmark", ["--depth", "1"], 1),
    ],
)
def test_module_cli_stdout_is_strict_json_without_runtime_warning(
    module, arguments, schema_version
):
    completed = subprocess.run(
        [sys.executable, "-m", module, *arguments],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "RuntimeWarning" not in completed.stderr
    assert json.loads(completed.stdout)["schema_version"] == schema_version
