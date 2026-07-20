"""Shared interface for all game-playing AI agents."""

from abc import ABC, abstractmethod

from game.game_state import GameState

from .models import AIDecision


class BaseAgent(ABC):
    """Choose one move for an immutable decision record without UI dependencies."""

    @abstractmethod
    def choose_move(self, state: GameState) -> AIDecision:
        """Return the agent's decision for ``state``."""
