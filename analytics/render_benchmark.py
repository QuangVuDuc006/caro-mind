"""Full-frame Pygame benchmark with explicit video-driver metadata."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
from collections.abc import Callable, Sequence
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("CAROMIND_REDUCED_MOTION", "1")

import pygame

from ai.models import AIDecision, CandidateScore, SearchMetrics
from game.game_state import GameMode
from ui.pygame_app import PygameApp

WINDOW_SIZE = (1180, 760)
BOARD_SIZE = 15


def _percentile(samples: list[int], percentile: float) -> float:
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, ceil(percentile * len(ordered)) - 1))
    return ordered[index] / 1_000_000


def _decision() -> AIDecision:
    candidates = tuple(
        CandidateScore((row, col), float(row * BOARD_SIZE + col))
        for row in range(BOARD_SIZE)
        for col in range(BOARD_SIZE)
    )
    move = (7, 7)
    evaluation = next(
        candidate.score for candidate in candidates if candidate.move == move
    )
    return AIDecision(
        move=move,
        evaluation=evaluation,
        candidates=candidates,
        metrics=SearchMetrics(depth=1, nodes=len(candidates), prunes=0, table_hits=0),
        principal_variation=(move,),
        agent_name="render-benchmark",
    )


def _driver_context(driver: str) -> dict[str, object]:
    if driver == "dummy":
        return {
            "headless": True,
            "timing_scope": (
                "SDL dummy software rendering; timings do not represent "
                "native GPU or compositor performance."
            ),
        }
    return {
        "headless": False,
        "timing_scope": (
            f"SDL {driver} full-frame rendering; timings are specific to this "
            "machine, display driver, and compositor."
        ),
    }


def _measure_scenario(
    render: Callable[[], None],
    *,
    frames: int,
    warmup: int,
    window_size: tuple[int, int],
) -> dict[str, object]:
    for _ in range(warmup):
        render()

    original_surface = pygame.Surface
    allocations: list[tuple[int, int]] = []

    def tracked_surface(size, *args, **kwargs):
        allocations.append(tuple(size))
        return original_surface(size, *args, **kwargs)

    samples: list[int] = []
    pygame.Surface = tracked_surface
    gc.collect()
    gc.disable()
    try:
        for _ in range(frames):
            started = perf_counter_ns()
            render()
            samples.append(perf_counter_ns() - started)
    finally:
        gc.enable()
        pygame.Surface = original_surface

    sizes: dict[str, int] = {}
    for width, height in allocations:
        key = f"{width}x{height}"
        sizes[key] = sizes.get(key, 0) + 1
    return {
        "p50_ms": round(_percentile(samples, 0.50), 4),
        "p95_ms": round(_percentile(samples, 0.95), 4),
        "surface_allocations": {
            "total": len(allocations),
            "per_frame": round(len(allocations) / frames, 4),
            "window_sized": allocations.count(window_size),
            "sizes": sizes,
        },
    }


def run_render_benchmark(*, frames: int, warmup: int = 10) -> dict[str, object]:
    """Measure full Pygame frames and report the active SDL video driver."""
    _positive_integer("frames", frames)
    _nonnegative_integer("warmup", warmup)

    app = PygameApp(size=BOARD_SIZE, mode=GameMode.HUMAN_VS_HUMAN)
    try:
        if app.screen.get_size() != WINDOW_SIZE:
            raise RuntimeError(
                f"expected {WINDOW_SIZE[0]}x{WINDOW_SIZE[1]} display, "
                f"got {app.screen.get_width()}x{app.screen.get_height()}"
            )
        app.reduced_motion = True
        decision = _decision()
        scenarios: dict[str, dict[str, object]] = {}

        app.last_decision = None
        app.hover_cell = None
        scenarios["idle"] = _measure_scenario(
            app.render,
            frames=frames,
            warmup=warmup,
            window_size=WINDOW_SIZE,
        )

        app.last_decision = decision
        app.hover_cell = None
        scenarios["heatmap"] = _measure_scenario(
            app.render,
            frames=frames,
            warmup=warmup,
            window_size=WINDOW_SIZE,
        )

        app.hover_cell = (4, 4)
        scenarios["hover"] = _measure_scenario(
            app.render,
            frames=frames,
            warmup=warmup,
            window_size=WINDOW_SIZE,
        )

        driver = pygame.display.get_driver()
        return {
            "schema_version": 1,
            "report_type": "pygame_render_benchmark",
            "environment": {
                "python": platform.python_version(),
                "pygame": pygame.version.ver,
                "sdl": ".".join(str(part) for part in pygame.get_sdl_version()),
                "platform": platform.platform(),
                "video_driver": driver,
                "window_size": list(WINDOW_SIZE),
                "board_size": BOARD_SIZE,
                "board_pixels": app.geometry.pixels,
                **_driver_context(driver),
            },
            "configuration": {"frames": frames, "warmup_frames": warmup},
            "scenarios": scenarios,
        }
    finally:
        app.close()


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _write_json(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(serialized)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload = run_render_benchmark(frames=args.frames, warmup=args.warmup)
        if args.output is not None:
            _write_json(args.output, payload)
        print(json.dumps(payload, sort_keys=True, allow_nan=False))
    except (OSError, RuntimeError, ValueError, pygame.error) as error:
        print(f"render benchmark failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "run_render_benchmark"]
