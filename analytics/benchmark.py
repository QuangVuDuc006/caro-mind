"""Reproducible fixed-position plain Minimax versus Alpha-Beta benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable, Sequence

from ai.expert_agent import ExpertAgent
from ai.heuristic_agent import HeuristicAgent
from ai.minimax_agent import MinimaxAgent
from analytics.tactical_fixtures import TacticalFixture, tactical_fixtures
from config import HARD_CANDIDATE_RADIUS, HARD_SEARCH_DEPTH, HARD_SEARCH_TOP_K
from game.game_state import GameMode, GameResult, GameState

Move = tuple[int, int]


class SearchMismatchError(RuntimeError):
    """Raised when pruning changes the selected move or its evaluation."""


@dataclass(frozen=True, slots=True)
class TacticalGateResult:
    """One deterministic agent decision against a tactical fixture contract."""

    agent: str
    agent_class: str
    fixture: str
    scenario_tag: str
    move: Move | None
    accepted_moves: frozenset[Move]
    deadline_seconds: float | None
    configured_depth: int | None

    @property
    def passed(self) -> bool:
        return self.move in self.accepted_moves


def run_tactical_release_gates(
    fixtures: Iterable[TacticalFixture] | None = None,
) -> tuple[TacticalGateResult, ...]:
    """Run deterministic tactical gates without wall-clock assertions.

    Hard and the actual production ``ExpertAgent`` run without deadlines so
    release outcomes depend on completed search depth rather than host speed.
    """
    selected = tactical_fixtures() if fixtures is None else tuple(fixtures)
    if not selected or any(not isinstance(item, TacticalFixture) for item in selected):
        raise ValueError("fixtures must contain TacticalFixture records")

    results: list[TacticalGateResult] = []
    for fixture in selected:
        agents: list[tuple[str, object, float | None]] = [
            (
                "hard",
                MinimaxAgent(
                    depth=HARD_SEARCH_DEPTH,
                    radius=HARD_CANDIDATE_RADIUS,
                    top_k=HARD_SEARCH_TOP_K,
                    time_limit_seconds=None,
                ),
                None,
            ),
            (
                "expert",
                ExpertAgent(time_limit_seconds=None),
                None,
            ),
        ]
        if fixture.medium_gate:
            agents.insert(0, ("medium", HeuristicAgent(), None))

        for label, agent, deadline in agents:
            decision = agent.choose_move(fixture.create_state())
            results.append(
                TacticalGateResult(
                    agent=label,
                    agent_class=type(agent).__name__,
                    fixture=fixture.name,
                    scenario_tag=fixture.scenario_tag,
                    move=decision.move,
                    accepted_moves=fixture.accepted_moves,
                    deadline_seconds=deadline,
                    configured_depth=getattr(
                        agent, "max_depth", getattr(agent, "depth", None)
                    ),
                )
            )
    return tuple(results)


@dataclass(frozen=True, slots=True)
class BenchmarkPosition:
    """A legal, named position reconstructed through the public game API."""

    name: str
    description: str
    size: int
    moves: tuple[Move, ...]

    def create_state(self) -> GameState:
        state = GameState(size=self.size, mode=GameMode.AI_VS_AI)
        for move in self.moves:
            if state.result is not GameResult.IN_PROGRESS:
                raise ValueError(f"position {self.name!r} becomes terminal too early")
            state.make_move(*move)
        if state.result is not GameResult.IN_PROGRESS:
            raise ValueError(f"position {self.name!r} must be non-terminal")
        return state


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Comparable decisions and search work for one fixed position."""

    position: str
    description: str
    source_position: BenchmarkPosition
    depth: int
    radius: int
    top_k: int
    minimax_move: Move
    minimax_score: float
    minimax_nodes: int
    minimax_prunes: int
    minimax_table_hits: int
    minimax_seconds: float
    alpha_beta_move: Move
    alpha_beta_score: float
    alpha_beta_nodes: int
    alpha_beta_prunes: int
    alpha_beta_table_hits: int
    alpha_beta_seconds: float

    @property
    def node_reduction(self) -> int:
        return self.minimax_nodes - self.alpha_beta_nodes

    @property
    def node_reduction_percent(self) -> float:
        if not self.minimax_nodes:
            return 0.0
        return self.node_reduction / self.minimax_nodes * 100.0

    def to_dict(self) -> dict[str, object]:
        return {
            "position": self.position,
            "description": self.description,
            "depth": self.depth,
            "radius": self.radius,
            "top_k": self.top_k,
            "ordering": "shared_tactical",
            "deadline_seconds": None,
            "moves_match": self.minimax_move == self.alpha_beta_move,
            "scores_match": self.minimax_score == self.alpha_beta_score,
            "minimax": {
                "move": list(self.minimax_move),
                "score": self.minimax_score,
                "nodes": self.minimax_nodes,
                "prunes": self.minimax_prunes,
                "table_hits": self.minimax_table_hits,
                "elapsed_seconds": self.minimax_seconds,
            },
            "alpha_beta": {
                "move": list(self.alpha_beta_move),
                "score": self.alpha_beta_score,
                "nodes": self.alpha_beta_nodes,
                "prunes": self.alpha_beta_prunes,
                "table_hits": self.alpha_beta_table_hits,
                "elapsed_seconds": self.alpha_beta_seconds,
            },
            "node_reduction": self.node_reduction,
            "node_reduction_percent": self.node_reduction_percent,
        }


def standard_positions() -> tuple[BenchmarkPosition, ...]:
    """Return stable attack, defense, and branching positions on a 9x9 board."""
    return (
        BenchmarkPosition(
            name="immediate_attack",
            description="X has an immediate horizontal winning move.",
            size=9,
            moves=(
                (4, 2),
                (0, 0),
                (4, 3),
                (0, 2),
                (4, 4),
                (1, 0),
                (4, 5),
                (1, 2),
            ),
        ),
        BenchmarkPosition(
            name="forced_defense",
            description="X must stop O's immediate horizontal win.",
            size=9,
            moves=(
                (0, 5),
                (4, 0),
                (1, 7),
                (4, 1),
                (2, 5),
                (4, 2),
                (2, 7),
                (4, 3),
            ),
        ),
        BenchmarkPosition(
            name="midgame_branching",
            description="An asymmetric midgame with several plausible continuations.",
            size=9,
            moves=(
                (4, 4),
                (4, 5),
                (3, 3),
                (5, 4),
                (5, 5),
                (3, 4),
                (2, 5),
                (5, 3),
                (6, 3),
            ),
        ),
    )


def benchmark_position(
    position: BenchmarkPosition,
    *,
    depth: int,
    radius: int = HARD_CANDIDATE_RADIUS,
    top_k: int = HARD_SEARCH_TOP_K,
) -> BenchmarkResult:
    """Compare identical no-deadline searches and reject correctness drift."""
    if not isinstance(position, BenchmarkPosition):
        raise ValueError("position must be a BenchmarkPosition")
    _positive_integer("depth", depth)
    _positive_integer("radius", radius)
    _positive_integer("top_k", top_k)

    common = {
        "depth": depth,
        "radius": radius,
        "top_k": top_k,
        "time_limit_seconds": None,
    }
    minimax = MinimaxAgent(use_alpha_beta=False, **common).choose_move(
        position.create_state()
    )
    alpha_beta = MinimaxAgent(use_alpha_beta=True, **common).choose_move(
        position.create_state()
    )
    if minimax.move is None or alpha_beta.move is None:
        raise SearchMismatchError(
            f"{position.name}: search returned no move for a legal active position"
        )
    if minimax.move != alpha_beta.move or minimax.evaluation != alpha_beta.evaluation:
        raise SearchMismatchError(
            f"{position.name}: Minimax returned {minimax.move}/{minimax.evaluation} "
            f"but Alpha-Beta returned {alpha_beta.move}/{alpha_beta.evaluation}"
        )

    return BenchmarkResult(
        position=position.name,
        description=position.description,
        source_position=position,
        depth=depth,
        radius=radius,
        top_k=top_k,
        minimax_move=minimax.move,
        minimax_score=minimax.evaluation,
        minimax_nodes=minimax.metrics.nodes,
        minimax_prunes=minimax.metrics.prunes,
        minimax_table_hits=minimax.metrics.table_hits,
        minimax_seconds=minimax.metrics.elapsed_seconds,
        alpha_beta_move=alpha_beta.move,
        alpha_beta_score=alpha_beta.evaluation,
        alpha_beta_nodes=alpha_beta.metrics.nodes,
        alpha_beta_prunes=alpha_beta.metrics.prunes,
        alpha_beta_table_hits=alpha_beta.metrics.table_hits,
        alpha_beta_seconds=alpha_beta.metrics.elapsed_seconds,
    )


def benchmark_search_optimizations(
    position: BenchmarkPosition,
    *,
    depth: int,
    radius: int = HARD_CANDIDATE_RADIUS,
    top_k: int = HARD_SEARCH_TOP_K,
) -> dict[str, dict[str, object]]:
    """Compare ordering and fixed-depth Alpha-Beta caching one toggle at a time."""

    if not isinstance(position, BenchmarkPosition):
        raise ValueError("position must be a BenchmarkPosition")
    _positive_integer("depth", depth)
    _positive_integer("radius", radius)
    _positive_integer("top_k", top_k)
    common = {
        "depth": depth,
        "use_alpha_beta": True,
        "radius": radius,
        "top_k": top_k,
        "time_limit_seconds": None,
    }
    unordered = MinimaxAgent(
        use_move_ordering=False,
        use_transposition_table=False,
        **common,
    ).choose_move(position.create_state())
    tactical = MinimaxAgent(
        use_move_ordering=True,
        use_transposition_table=False,
        **common,
    ).choose_move(position.create_state())
    cache_off = MinimaxAgent(
        use_move_ordering=True,
        use_transposition_table=False,
        **common,
    ).choose_move(position.create_state())
    cache_on = MinimaxAgent(
        use_move_ordering=True,
        use_transposition_table=True,
        **common,
    ).choose_move(position.create_state())

    return {
        "ordering": _controlled_comparison(
            position,
            depth=depth,
            radius=radius,
            top_k=top_k,
            comparison="move_ordering",
            first_name="unordered",
            first=unordered,
            second_name="tactical",
            second=tactical,
            fixed={"alpha_beta": True, "transposition_table": False},
        ),
        "transposition_table": _controlled_comparison(
            position,
            depth=depth,
            radius=radius,
            top_k=top_k,
            comparison="transposition_table",
            first_name="cache_off",
            first=cache_off,
            second_name="cache_on",
            second=cache_on,
            fixed={"alpha_beta": True, "ordering": "tactical"},
        ),
    }


def _controlled_comparison(
    position: BenchmarkPosition,
    *,
    depth: int,
    radius: int,
    top_k: int,
    comparison: str,
    first_name: str,
    first,
    second_name: str,
    second,
    fixed: dict[str, object],
) -> dict[str, object]:
    if first.move is None or second.move is None:
        raise SearchMismatchError(
            f"{position.name} {comparison}: search returned no legal move"
        )
    if first.move != second.move or first.evaluation != second.evaluation:
        raise SearchMismatchError(
            f"{position.name} {comparison}: {first_name} returned "
            f"{first.move}/{first.evaluation} but {second_name} returned "
            f"{second.move}/{second.evaluation}"
        )
    return {
        "position": position.name,
        "description": position.description,
        "comparison": comparison,
        "depth": depth,
        "radius": radius,
        "top_k": top_k,
        "deadline_seconds": None,
        "fixed": fixed,
        "run_names": [first_name, second_name],
        "moves_match": True,
        "scores_match": True,
        first_name: _decision_metrics(first),
        second_name: _decision_metrics(second),
    }


def _decision_metrics(decision) -> dict[str, object]:
    return {
        "move": list(decision.move),
        "score": decision.evaluation,
        "nodes": decision.metrics.nodes,
        "prunes": decision.metrics.prunes,
        "table_hits": decision.metrics.table_hits,
        "elapsed_seconds": decision.metrics.elapsed_seconds,
    }


def run_benchmarks(
    *,
    depth: int = HARD_SEARCH_DEPTH,
    positions: Iterable[BenchmarkPosition] | None = None,
    radius: int = HARD_CANDIDATE_RADIUS,
    top_k: int = HARD_SEARCH_TOP_K,
) -> tuple[BenchmarkResult, ...]:
    """Run every supplied position with one shared search configuration."""
    selected = standard_positions() if positions is None else tuple(positions)
    if not selected:
        raise ValueError("positions must contain at least one benchmark position")
    return tuple(
        benchmark_position(position, depth=depth, radius=radius, top_k=top_k)
        for position in selected
    )


def benchmark_report(
    results: Iterable[BenchmarkResult],
) -> dict[str, object]:
    """Build the strict JSON report without treating wall time as correctness."""
    captured = tuple(results)
    if not captured:
        raise ValueError("results must contain at least one benchmark result")
    first = captured[0]
    if any(
        (result.depth, result.radius, result.top_k)
        != (first.depth, first.radius, first.top_k)
        for result in captured
    ):
        raise ValueError("benchmark results must share one search configuration")
    controlled: dict[str, list[dict[str, object]]] = {
        "ordering": [],
        "transposition_table": [],
    }
    for result in captured:
        comparisons = benchmark_search_optimizations(
            result.source_position,
            depth=result.depth,
            radius=result.radius,
            top_k=result.top_k,
        )
        for name in controlled:
            controlled[name].append(comparisons[name])
    return {
        "schema_version": 1,
        "report_type": "search_benchmark",
        "configuration": {
            "depth": first.depth,
            "radius": first.radius,
            "top_k": first.top_k,
            "ordering": "shared_tactical",
            "deadline_seconds": None,
        },
        "correctness": {
            "moves_match": all(
                result.minimax_move == result.alpha_beta_move for result in captured
            ),
            "scores_match": all(
                result.minimax_score == result.alpha_beta_score for result in captured
            ),
            "timing_is_informational": True,
        },
        "controlled_comparisons": controlled,
        "positions": [result.to_dict() for result in captured],
    }


def format_results(
    results: Iterable[BenchmarkResult],
    controlled_comparisons: dict[str, list[dict[str, object]]] | None = None,
) -> str:
    """Return a readable comparison table for stderr/terminal display."""
    captured = tuple(results)
    lines = [
        "Search benchmark (plain Minimax vs Alpha-Beta)",
        "position             move     score       minimax nodes  AB nodes  prunes  node reduction",
    ]
    for result in captured:
        move = f"{result.minimax_move[0]},{result.minimax_move[1]}"
        lines.append(
            f"{result.position:<20} {move:<8} {result.minimax_score:>10.1f}  "
            f"{result.minimax_nodes:>13}  {result.alpha_beta_nodes:>8}  "
            f"{result.alpha_beta_prunes:>6}  "
            f"{result.node_reduction_percent:>12.2f}%"
        )
        lines.append(
            f"  time: minimax={result.minimax_seconds:.6f}s  "
            f"alpha-beta={result.alpha_beta_seconds:.6f}s"
        )
    if controlled_comparisons is not None:
        lines.extend(("", "Controlled move-ordering comparison"))
        lines.extend(
            _format_controlled_record(record)
            for record in controlled_comparisons["ordering"]
        )
        lines.extend(("", "Controlled transposition table comparison"))
        lines.extend(
            _format_controlled_record(record)
            for record in controlled_comparisons["transposition_table"]
        )
    return "\n".join(lines)


def _format_controlled_record(record: dict[str, object]) -> str:
    first_name, second_name = record["run_names"]
    first = record[first_name]
    second = record[second_name]
    return (
        f"{record['position']:<20} {first_name}={first['nodes']} nodes/"
        f"{first['prunes']} prunes/{first['table_hits']} hits/"
        f"{first['elapsed_seconds']:.6f}s  {second_name}={second['nodes']} nodes/"
        f"{second['prunes']} prunes/{second['table_hits']} hits/"
        f"{second['elapsed_seconds']:.6f}s  equal move/score"
    )


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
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
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        results = run_benchmarks(depth=args.depth)
        payload = benchmark_report(results)
        if args.output is not None:
            _write_json(args.output, payload)
        print(
            format_results(results, payload["controlled_comparisons"]),
            file=sys.stderr,
        )
        print(json.dumps(payload, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, SearchMismatchError) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BenchmarkPosition",
    "BenchmarkResult",
    "SearchMismatchError",
    "TacticalGateResult",
    "benchmark_position",
    "benchmark_report",
    "benchmark_search_optimizations",
    "format_results",
    "main",
    "run_benchmarks",
    "run_tactical_release_gates",
    "standard_positions",
]
