"""Validated construction for the built-in AI difficulty portfolio."""

from config import AI_DIFFICULTIES, HARD_TIME_LIMIT_SECONDS

from .base_agent import BaseAgent
from .expert_agent import ExpertAgent
from .heuristic_agent import HeuristicAgent
from .minimax_agent import MinimaxAgent
from .random_agent import RandomAgent

AGENT_SPECS = AI_DIFFICULTIES


def create_agent(spec: str, *, seed: int | None = None) -> BaseAgent:
    """Build one of the four named AI levels after validating its specification."""

    if not isinstance(spec, str):
        raise ValueError("agent specification must be a string")
    normalized = spec.strip().lower()
    if normalized not in AGENT_SPECS:
        choices = ", ".join(AGENT_SPECS)
        raise ValueError(f"unknown agent {spec!r}; choose one of: {choices}")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or None")

    if normalized == "easy":
        return RandomAgent(seed=seed)
    if normalized == "medium":
        return HeuristicAgent()
    if normalized == "hard":
        return MinimaxAgent(time_limit_seconds=HARD_TIME_LIMIT_SECONDS)
    return ExpertAgent()


__all__ = ["AGENT_SPECS", "create_agent"]
