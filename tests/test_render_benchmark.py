import importlib.util
import json
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from game.constants import PLAYER_X
from game.game_state import GameState
from ui import theme
from ui.board_renderer import BoardRenderer
from ui.heatmap import heat_color
from ui.layout import BoardGeometry


def _snapshot_with_move():
    state = GameState(size=15)
    state.make_move(7, 7)
    return state.snapshot()


def _draw_complex_frame(
    renderer: BoardRenderer,
    surface: pygame.Surface,
    geometry: BoardGeometry,
) -> None:
    renderer.draw(
        surface,
        _snapshot_with_move(),
        geometry,
        hover_cell=(4, 4),
        heatmap={(3, 3): 0.25, (7, 7): 1.0},
        preview_player=PLAYER_X,
    )


def test_renderer_reuses_one_board_sized_scratch_surface(monkeypatch):
    renderer = BoardRenderer()
    geometry = BoardGeometry(left=20, top=20, pixels=700, size=15)
    surface = pygame.Surface((1180, 760))
    _draw_complex_frame(renderer, surface, geometry)

    original_surface = pygame.Surface
    allocations: list[tuple[int, int]] = []

    def tracked_surface(size, *args, **kwargs):
        allocations.append(tuple(size))
        return original_surface(size, *args, **kwargs)

    monkeypatch.setattr("ui.board_renderer.pygame.Surface", tracked_surface)
    _draw_complex_frame(renderer, surface, geometry)

    assert surface.get_size() not in allocations
    assert (geometry.pixels, geometry.pixels) not in allocations


def test_renderer_replaces_scratch_once_when_board_pixel_size_changes(monkeypatch):
    renderer = BoardRenderer()
    initial = BoardGeometry(left=20, top=20, pixels=700, size=15)
    resized = BoardGeometry(left=15, top=15, pixels=600, size=15)
    initial_surface = pygame.Surface((1180, 760))
    resized_surface = pygame.Surface((1000, 700))
    _draw_complex_frame(renderer, initial_surface, initial)

    original_surface = pygame.Surface
    allocations: list[tuple[int, int]] = []

    def tracked_surface(size, *args, **kwargs):
        allocations.append(tuple(size))
        return original_surface(size, *args, **kwargs)

    monkeypatch.setattr("ui.board_renderer.pygame.Surface", tracked_surface)
    _draw_complex_frame(renderer, resized_surface, resized)

    assert allocations.count((resized.pixels, resized.pixels)) == 1
    assert resized_surface.get_size() not in allocations


def test_reused_scratch_is_cleared_between_frames():
    renderer = BoardRenderer()
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)
    snapshot = GameState(size=15).snapshot()
    surface = pygame.Surface((640, 640))

    renderer.draw(surface, snapshot, geometry, heatmap={(0, 0): 1.0})
    renderer.draw(surface, snapshot, geometry, heatmap={(1, 1): 1.0})

    assert surface.get_at(geometry.cell_to_center(0, 0))[:3] == theme.BOARD
    assert surface.get_at(geometry.cell_to_center(1, 1))[:3] != theme.BOARD


def test_out_of_range_heatmap_entries_do_not_leave_stale_pixels_after_resize():
    renderer = BoardRenderer()
    snapshot = GameState(size=15).snapshot()
    first = BoardGeometry(left=20, top=20, pixels=600, size=15)
    second = BoardGeometry(left=10, top=10, pixels=450, size=15)
    surface = pygame.Surface((640, 640))

    renderer.draw(surface, snapshot, first, heatmap={(0, 0): 1.0})
    surface.fill(theme.BACKGROUND)
    renderer.draw(
        surface,
        snapshot,
        second,
        heatmap={(-1, 0): 1.0, (15, 0): 1.0, (0, 15): 1.0, (2, 2): 0.5},
    )

    assert surface.get_at(second.cell_to_center(0, 0))[:3] == theme.BOARD
    assert surface.get_at(second.cell_to_center(2, 2))[:3] != theme.BOARD
    assert (
        surface.get_at((first.left + first.pixels - 1, first.top + 10))[:3]
        == theme.BACKGROUND
    )


def test_heatmap_keeps_grid_and_stone_paint_order():
    renderer = BoardRenderer()
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)
    surface = pygame.Surface((640, 640))
    snapshot = _snapshot_with_move()

    renderer.draw(surface, snapshot, geometry, heatmap={(7, 7): 1.0})

    assert surface.get_at((geometry.left, geometry.top + 100))[:3] == theme.GRID
    assert surface.get_at(geometry.cell_to_center(7, 7))[:3] == theme.X_STONE
    assert surface.get_at(geometry.cell_to_center(0, 0))[:3] == theme.BOARD
    assert heat_color(1.0)[3] > 0


def test_render_benchmark_module_exists():
    assert importlib.util.find_spec("tools.render_benchmark") is not None
    assert importlib.util.find_spec("analytics.render_benchmark") is None


def test_render_benchmark_exposes_runner():
    from tools import render_benchmark

    assert callable(getattr(render_benchmark, "run_render_benchmark", None))


@pytest.mark.parametrize(
    "samples,percentile,expected",
    [
        ([1_000_000], 0.95, 1.0),
        ([1_000_000, 2_000_000], 0.95, 2.0),
        ([1_000_000, 2_000_000, 3_000_000], 0.95, 3.0),
        ([1_000_000, 2_000_000], 0.50, 1.0),
    ],
)
def test_render_percentile_uses_nearest_rank(samples, percentile, expected):
    from tools.render_benchmark import _percentile

    assert _percentile(samples, percentile) == expected


def test_scenario_uses_nearest_rank_for_both_reported_percentiles(monkeypatch):
    from tools.render_benchmark import _measure_scenario

    timestamps = iter((0, 1_000_000, 10_000_000, 13_000_000))
    monkeypatch.setattr(
        "tools.render_benchmark.perf_counter_ns",
        lambda: next(timestamps),
    )

    result = _measure_scenario(
        lambda: None,
        frames=2,
        warmup=0,
        window_size=(1180, 760),
    )

    assert result["p50_ms"] == 1.0
    assert result["p95_ms"] == 3.0


def test_render_environment_description_follows_actual_driver():
    from tools.render_benchmark import _driver_context

    dummy = _driver_context("dummy")
    native = _driver_context("windows")

    assert dummy["headless"] is True
    assert "SDL dummy" in dummy["timing_scope"]
    assert native["headless"] is False
    assert "windows" in native["timing_scope"]
    assert "SDL dummy" not in native["timing_scope"]


def test_synthetic_decision_evaluation_matches_selected_candidate():
    from tools.render_benchmark import _decision

    decision = _decision()
    selected = next(
        candidate
        for candidate in decision.candidates
        if candidate.move == decision.move
    )

    assert decision.evaluation == selected.score


def test_render_benchmark_reports_timings_and_explicit_allocations():
    from tools.render_benchmark import _driver_context, run_render_benchmark

    report = run_render_benchmark(frames=3, warmup=1)

    assert report["schema_version"] == 1
    assert report["report_type"] == "pygame_render_benchmark"
    driver = report["environment"]["video_driver"]
    expected_driver_context = _driver_context(driver)
    assert report["environment"]["headless"] == expected_driver_context["headless"]
    assert (
        report["environment"]["timing_scope"] == expected_driver_context["timing_scope"]
    )
    assert report["environment"]["window_size"] == [1180, 760]
    assert report["environment"]["board_size"] == 15
    assert report["configuration"] == {"frames": 3, "warmup_frames": 1}
    assert set(report["scenarios"]) == {"idle", "heatmap", "hover"}
    for result in report["scenarios"].values():
        assert result["p50_ms"] >= 0
        assert result["p95_ms"] >= result["p50_ms"]
        assert result["surface_allocations"]["total"] >= 0
        assert result["surface_allocations"]["window_sized"] == 0
        assert isinstance(result["surface_allocations"]["sizes"], dict)


@pytest.mark.parametrize("frames,warmup", [(0, 1), (-1, 1), (1, -1), (True, 1)])
def test_render_benchmark_rejects_invalid_frame_counts(frames, warmup):
    from tools.render_benchmark import run_render_benchmark

    with pytest.raises(ValueError):
        run_render_benchmark(frames=frames, warmup=warmup)


def test_render_benchmark_cli_writes_same_strict_json_to_stdout_and_file(
    tmp_path,
    capsys,
):
    from tools.render_benchmark import main

    output = tmp_path / "render.json"
    exit_code = main(["--frames", "2", "--warmup", "1", "--output", str(output)])

    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    file_report = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert captured.err == ""
    assert stdout_report == file_report
    assert stdout_report["configuration"]["frames"] == 2


def test_render_report_replace_failure_preserves_destination_and_cleans_temp(
    tmp_path,
    monkeypatch,
    capsys,
):
    from tools import render_benchmark

    destination = tmp_path / "render.json"
    original = b'{"existing": true}\n'
    destination.write_bytes(original)

    def fail_replace(source, target):
        raise OSError("forced replace failure")

    monkeypatch.setattr(render_benchmark.os, "replace", fail_replace)

    assert (
        render_benchmark.main(
            ["--frames", "1", "--warmup", "0", "--output", str(destination)]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "forced replace failure" in captured.err
    assert destination.read_bytes() == original
    assert list(tmp_path.glob(f".{destination.name}.*.tmp")) == []
