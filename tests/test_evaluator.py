import ai.evaluator as evaluator
from ai.evaluator import evaluate_board, rank_moves, score_move
from game.board import Board
from game.constants import PLAYER_O, PLAYER_X


def line_board(length: int, open_left: bool = True) -> Board:
    board = Board(15)
    start = 4 if open_left else 0
    for col in range(start, start + length):
        board.make_move(7, col, PLAYER_X)
    return board


def test_five_scores_above_open_four():
    assert evaluate_board(line_board(5), PLAYER_X) > evaluate_board(
        line_board(4), PLAYER_X
    )


def test_open_four_scores_above_blocked_four():
    open_board = line_board(4)
    blocked = line_board(4, open_left=False)
    blocked.make_move(7, 4, PLAYER_O)

    assert evaluate_board(open_board, PLAYER_X) > evaluate_board(blocked, PLAYER_X)


def test_immediate_winning_move_has_terminal_priority():
    board = line_board(4)

    winning = score_move(board, (7, 8), PLAYER_X)
    quiet = score_move(board, (6, 8), PLAYER_X)

    assert winning > quiet


def test_evaluation_is_symmetric_between_player_perspectives():
    board = Board(15)
    swapped = Board(15)
    for col in range(4, 7):
        board.make_move(7, col, PLAYER_X)
        swapped.make_move(7, col, PLAYER_O)
    for row in range(3, 5):
        board.make_move(row, 10, PLAYER_O)
        swapped.make_move(row, 10, PLAYER_X)

    assert evaluate_board(board, PLAYER_X) == evaluate_board(swapped, PLAYER_O)


def test_scoring_and_ranking_do_not_mutate_board():
    board = line_board(3)
    before = (board.key(), board.moves, board.occupied_count)

    score_move(board, (7, 7), PLAYER_X)
    rank_moves(board, [(6, 7), (7, 7)], PLAYER_X)

    assert (board.key(), board.moves, board.occupied_count) == before


def test_rank_moves_sorts_equal_scores_in_row_major_order():
    board = Board(15)

    ranked = rank_moves(board, [(8, 8), (6, 6)], PLAYER_X)

    assert [candidate.move for candidate in ranked] == [(6, 6), (8, 8)]


def test_score_move_rejects_an_occupied_cell():
    board = Board(15)
    board.make_move(7, 7, PLAYER_X)

    try:
        score_move(board, (7, 7), PLAYER_O)
    except ValueError as error:
        assert str(error) == "Move must name an empty in-bounds cell: (7, 7)"
    else:
        raise AssertionError("occupied moves must be rejected")


def test_board_evaluation_traverses_maximal_lines_once(monkeypatch):
    calls = 0
    original = evaluator._iter_lines

    def counted_lines(board):
        nonlocal calls
        calls += 1
        yield from original(board)

    monkeypatch.setattr(evaluator, "_iter_lines", counted_lines)

    evaluate_board(line_board(3), PLAYER_X)

    assert calls == 1


def test_move_scoring_only_inspects_candidate_axes(monkeypatch):
    def forbid_full_board_scan(board):
        raise AssertionError("score_move must not rescan every board line")

    monkeypatch.setattr(evaluator, "_iter_lines", forbid_full_board_scan)

    assert score_move(line_board(3), (7, 7), PLAYER_X) > 0
