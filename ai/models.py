"""Immutable data exchanged between AI agents and presentation code."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CandidateScore:
    move: tuple[int, int]
    score: float


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    depth: int = 0
    nodes: int = 0
    prunes: int = 0
    table_hits: int = 0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class AIDecision:
    move: tuple[int, int] | None
    evaluation: float
    candidates: tuple[CandidateScore, ...]
    metrics: SearchMetrics
    principal_variation: tuple[tuple[int, int], ...]
    agent_name: str
