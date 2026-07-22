from .board import Board
from .constants import EMPTY

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def check_win_from(board: Board, row: int, col: int, win_length: int = 5) -> bool:
    return bool(winning_line_from(board, row, col, win_length))


def winning_line_from(
    board: Board,
    row: int,
    col: int,
    win_length: int = 5,
) -> tuple[tuple[int, int], ...]:
    if not board.in_bounds(row, col):
        return ()

    player = board.cells[row][col]
    if player == EMPTY:
        return ()

    for row_step, col_step in DIRECTIONS:
        before = _positions(
            board,
            row,
            col,
            -row_step,
            -col_step,
            player,
        )
        after = _positions(board, row, col, row_step, col_step, player)
        line = tuple(reversed(before)) + ((row, col),) + tuple(after)
        if len(line) >= win_length:
            return line
    return ()


def is_draw(board: Board) -> bool:
    return board.occupied_count == board.size * board.size


def _positions(
    board: Board,
    row: int,
    col: int,
    row_step: int,
    col_step: int,
    player: int,
) -> list[tuple[int, int]]:
    positions = []
    row += row_step
    col += col_step
    while board.in_bounds(row, col) and board.cells[row][col] == player:
        positions.append((row, col))
        row += row_step
        col += col_step
    return positions
