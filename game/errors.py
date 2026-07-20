class GameError(ValueError):
    """Base class for recoverable game-domain violations."""


class InvalidMoveError(GameError):
    """Raised when a move has an invalid player or position."""


class CellOccupiedError(GameError):
    """Raised when a move targets a non-empty cell."""


class WrongTurnError(GameError):
    """Raised when a move is submitted for the non-active player."""


class GameFinishedError(GameError):
    """Raised when a move is attempted after the game has ended."""
