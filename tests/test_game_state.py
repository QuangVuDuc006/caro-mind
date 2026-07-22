import pytest

from game.constants import PLAYER_O, PLAYER_X
from game.errors import GameFinishedError, WrongTurnError
from game.game_state import GameMode, GameResult, GameState


def test_x_starts_and_turns_alternate():
    state = GameState(size=15, mode=GameMode.HUMAN_VS_HUMAN)
    state.make_move(7, 7)
    assert state.current_player == PLAYER_O
    state.make_move(7, 8)
    assert state.current_player == PLAYER_X


def test_wrong_explicit_player_is_rejected():
    state = GameState()
    with pytest.raises(WrongTurnError):
        state.make_move(7, 7, PLAYER_O)


def test_win_locks_game_until_undo_or_restart():
    state = GameState()
    for col in range(4):
        state.make_move(3, col)
        state.make_move(4, col)
    state.make_move(3, 4)
    assert state.result == GameResult.X_WINS
    assert state.snapshot().winning_cells == tuple((3, col) for col in range(5))
    with pytest.raises(GameFinishedError):
        state.make_move(5, 5)
    state.undo_move()
    assert state.result == GameResult.IN_PROGRESS
    assert state.snapshot().winning_cells == ()


def test_restart_and_snapshot_are_independent():
    state = GameState(size=20, mode=GameMode.HUMAN_VS_AI)
    state.make_move(10, 10)
    snapshot = state.snapshot()
    state.restart()
    assert snapshot.cells[10][10] == PLAYER_X
    assert state.board.occupied_count == 0
    assert state.board.size == 20
    assert state.mode == GameMode.HUMAN_VS_AI


def test_copy_preserves_terminal_state_and_is_independently_mutable():
    state = GameState(size=20, mode=GameMode.AI_VS_AI)
    for col in range(4):
        state.make_move(3, col)
        state.make_move(4, col)
    state.make_move(3, 4)

    clone = state.copy()

    assert clone.snapshot() == state.snapshot()
    assert clone.result == GameResult.X_WINS
    assert clone.mode == GameMode.AI_VS_AI

    clone.undo_move()
    clone.make_move(5, 5)
    assert clone.snapshot() != state.snapshot()
    assert state.result == GameResult.X_WINS
    assert state.board.occupied_count == 9

    clone.restart()
    assert clone.board.occupied_count == 0
    assert clone.board.size == 20
    assert clone.mode == GameMode.AI_VS_AI
    assert state.snapshot().moves[-1].position == (3, 4)


def test_full_board_final_winning_move_takes_precedence_over_draw():
    state = GameState(size=5)
    final_position = (0, 4)
    final_cells = (
        (PLAYER_X, PLAYER_X, PLAYER_X, PLAYER_X, PLAYER_X),
        (PLAYER_O, PLAYER_X, PLAYER_O, PLAYER_X, PLAYER_O),
        (PLAYER_X, PLAYER_O, PLAYER_X, PLAYER_O, PLAYER_X),
        (PLAYER_O, PLAYER_X, PLAYER_O, PLAYER_X, PLAYER_O),
        (PLAYER_O, PLAYER_O, PLAYER_X, PLAYER_O, PLAYER_O),
    )
    x_positions = [
        (row, col)
        for row, cells in enumerate(final_cells)
        for col, player in enumerate(cells)
        if player == PLAYER_X and (row, col) != final_position
    ]
    o_positions = [
        (row, col)
        for row, cells in enumerate(final_cells)
        for col, player in enumerate(cells)
        if player == PLAYER_O
    ]

    for x_move, o_move in zip(x_positions, o_positions, strict=True):
        state.make_move(*x_move)
        state.make_move(*o_move)

    assert state.result is GameResult.IN_PROGRESS
    assert state.board.occupied_count == 24

    state.make_move(*final_position)

    assert state.board.occupied_count == 25
    assert state.result is GameResult.X_WINS
