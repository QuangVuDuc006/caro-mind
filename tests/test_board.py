import pytest

from game.board import Board
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.errors import CellOccupiedError, InvalidMoveError


def test_board_defaults_to_fifteen():
    board = Board()
    assert board.size == 15
    assert board.occupied_count == 0
    assert all(cell == EMPTY for row in board.cells for cell in row)


def test_board_supports_twenty():
    assert Board(20).size == 20


def test_make_and_undo_restore_board():
    board = Board(15)
    move = board.make_move(4, 7, PLAYER_X)
    assert move.position == (4, 7)
    assert board.cells[4][7] == PLAYER_X
    assert board.undo_move() == move
    assert board.cells[4][7] == EMPTY


def test_rejects_occupied_and_out_of_bounds_moves():
    board = Board(15)
    board.make_move(0, 0, PLAYER_X)
    with pytest.raises(CellOccupiedError):
        board.make_move(0, 0, PLAYER_O)
    with pytest.raises(InvalidMoveError):
        board.make_move(-1, 0, PLAYER_O)


def test_rejects_unknown_player_without_mutating_board():
    board = Board(15)

    with pytest.raises(InvalidMoveError, match="Unknown player: 0"):
        board.make_move(7, 7, EMPTY)

    assert board.occupied_count == 0
    assert board.moves == ()


def test_rejects_undo_on_an_empty_board():
    board = Board(15)

    with pytest.raises(InvalidMoveError, match="No moves to undo"):
        board.undo_move()


def test_copy_and_key_are_independent():
    board = Board(15)
    board.make_move(7, 7, PLAYER_X)
    clone = board.copy()
    clone.make_move(7, 8, PLAYER_O)
    assert board.cells[7][8] == EMPTY
    assert clone.key() != board.key()
