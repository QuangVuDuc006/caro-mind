class GameError(ValueError):
    """Base class for recoverable game-domain violations."""


class InvalidMoveError(GameError):
    """Raised when a move has an invalid player or position."""


class CellOccupiedError(GameError):
    """Raised when a move targets a non-empty cell."""
