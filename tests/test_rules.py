import pytest

from game.board import Board
from game.constants import PLAYER_O, PLAYER_X
from game.rules import check_win_from, is_draw


@pytest.mark.parametrize(
    "start,delta",
    [
        ((3, 2), (0, 1)),
        ((2, 3), (1, 0)),
        ((2, 2), (1, 1)),
        ((2, 8), (1, -1)),
    ],
)
def test_detects_five_in_every_axis(start, delta):
    board = Board(15)
    for index in range(5):
        row = start[0] + delta[0] * index
        col = start[1] + delta[1] * index
        board.make_move(row, col, PLAYER_X)
    assert check_win_from(board, row, col)


def test_six_contiguous_stones_also_win():
    board = Board(15)
    for col in range(6):
        board.make_move(4, col, PLAYER_O)
    assert check_win_from(board, 4, 2)


def test_broken_and_short_lines_do_not_win():
    board = Board(15)
    for col in (1, 2, 4, 5, 6):
        board.make_move(5, col, PLAYER_X)
    assert not check_win_from(board, 5, 6)


def test_full_non_winning_board_is_draw():
    board = Board(5)
    pattern = (
        (1, 1, -1, 1, -1),
        (-1, -1, 1, -1, 1),
        (1, 1, -1, 1, -1),
        (-1, -1, 1, -1, 1),
        (1, -1, 1, -1, 1),
    )
    for row in range(5):
        for col in range(5):
            board.make_move(row, col, pattern[row][col])
    assert is_draw(board)
