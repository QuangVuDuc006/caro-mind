from .constants import EMPTY, PLAYERS
from .errors import CellOccupiedError, InvalidMoveError
from .move import Move


class Board:
    def __init__(self, size: int = 15) -> None:
        if size < 5:
            raise ValueError("Board size must be at least 5")
        self.size = size
        self._cells = [[EMPTY for _ in range(size)] for _ in range(size)]
        self._moves: list[Move] = []
        self._occupied_count = 0

    @property
    def cells(self) -> list[list[int]]:
        """Grid rows for reading; callers must not mutate them directly."""
        return self._cells

    @property
    def occupied_count(self) -> int:
        return self._occupied_count

    @property
    def moves(self) -> tuple[Move, ...]:
        return tuple(self._moves)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    def make_move(self, row: int, col: int, player: int) -> Move:
        if player not in PLAYERS:
            raise InvalidMoveError(f"Unknown player: {player}")
        if not self.in_bounds(row, col):
            raise InvalidMoveError(f"Move is out of bounds: ({row}, {col})")
        if self._cells[row][col] != EMPTY:
            raise CellOccupiedError(f"Cell is occupied: ({row}, {col})")

        move = Move(row, col, player)
        self._cells[row][col] = player
        self._moves.append(move)
        self._occupied_count += 1
        return move

    def undo_move(self) -> Move:
        if not self._moves:
            raise InvalidMoveError("No moves to undo")
        move = self._moves.pop()
        self._cells[move.row][move.col] = EMPTY
        self._occupied_count -= 1
        return move

    def copy(self) -> "Board":
        clone = Board(self.size)
        clone._cells = [row.copy() for row in self._cells]
        clone._moves = self._moves.copy()
        clone._occupied_count = self._occupied_count
        return clone

    def key(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(row) for row in self._cells)
