from .board import Board
from .constants import EMPTY

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def check_win_from(board: Board, row: int, col: int, win_length: int = 5) -> bool:
    if not board.in_bounds(row, col):
        return False

    player = board.cells[row][col]
    if player == EMPTY:
        return False

    for row_step, col_step in DIRECTIONS:
        count = 1
        count += _count(board, row, col, row_step, col_step, player)
        count += _count(board, row, col, -row_step, -col_step, player)
        if count >= win_length:
            return True
    return False


def is_draw(board: Board) -> bool:
    return board.occupied_count == board.size * board.size


def _count(board: Board, row: int, col: int, row_step: int, col_step: int, player: int) -> int:
    count = 0
    row += row_step
    col += col_step
    while board.in_bounds(row, col) and board.cells[row][col] == player:
        count += 1
        row += row_step
        col += col_step
    return count
