"""Versioned match analytics records, evaluation, and log writers."""

from importlib import import_module
from typing import TYPE_CHECKING

from .match_logger import JsonlMatchLogger
from .models import MatchRecord, PlayerDescriptor

if TYPE_CHECKING:
    from .benchmark import BenchmarkResult
    from .evaluation import EvaluationSummary

__all__ = [
    "BenchmarkResult",
    "EvaluationSummary",
    "JsonlMatchLogger",
    "MatchRecord",
    "PlayerDescriptor",
    "run_benchmarks",
    "run_evaluation",
    "run_match",
]


def __getattr__(name: str):
    """Load CLI-owned exports lazily so ``python -m`` does not preload modules."""
    modules = {
        "BenchmarkResult": ".benchmark",
        "run_benchmarks": ".benchmark",
        "EvaluationSummary": ".evaluation",
        "run_evaluation": ".evaluation",
        "run_match": ".evaluation",
    }
    module_name = modules.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
