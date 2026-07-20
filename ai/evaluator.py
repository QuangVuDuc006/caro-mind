"""Shared explainable pattern evaluation and deterministic move ranking."""

from collections.abc import Iterable, Iterator, Sequence

from config import (
    CENTER_WEIGHT,
    DEFENSE_WEIGHT,
    LOCAL_DENSITY_WEIGHT,
    PATTERN_SCORES,
    WIN_SCORE,
)
from game.board import Board
from game.constants import EMPTY, PLAYER_O, PLAYER_X, PLAYERS, opponent
from game.rules import check_win_from

from .models import CandidateScore

Move = tuple[int, int]


def _iter_lines(board: Board) -> Iterator[list[int]]:
    """Yield each maximal row, column, and diagonal exactly once."""
    size = board.size
    cells = board.cells

    yield from cells
    for col in range(size):
        yield [cells[row][col] for row in range(size)]

    for start_col in range(size):
        yield [cells[offset][start_col + offset] for offset in range(size - start_col)]
    for start_row in range(1, size):
        yield [cells[start_row + offset][offset] for offset in range(size - start_row)]

    for start_col in range(size):
        yield [cells[offset][start_col - offset] for offset in range(start_col + 1)]
    for start_row in range(1, size):
        yield [
            cells[start_row + offset][size - 1 - offset]
            for offset in range(size - start_row)
        ]


def _pattern_value(length: int, open_ends: int) -> float:
    if length >= 5:
        return PATTERN_SCORES[(5, 0)]
    return PATTERN_SCORES.get((length, open_ends), 0.0)


def _line_patterns(line: Sequence[int]) -> tuple[float, float, bool, bool]:
    """Parse one line into X/O pattern totals and terminal-run flags."""
    x_score = 0.0
    o_score = 0.0
    x_wins = False
    o_wins = False
    index = 0
    while index < len(line):
        if line[index] == EMPTY:
            index += 1
            continue

        run_player = line[index]
        start = index
        while index < len(line) and line[index] == run_player:
            index += 1
        length = index - start
        open_ends = int(start > 0 and line[start - 1] == EMPTY) + int(
            index < len(line) and line[index] == EMPTY
        )
        value = _pattern_value(length, open_ends)
        if run_player == PLAYER_X:
            x_score += value
            x_wins = x_wins or length >= 5
        else:
            o_score += value
            o_wins = o_wins or length >= 5
    return x_score, o_score, x_wins, o_wins


def _winner_from_flags(board: Board, x_wins: bool, o_wins: bool) -> int | None:
    if x_wins and o_wins:
        # A legal game stops on the move that creates its first five. If a raw
        # Board contains both, its last mover is the only meaningful precedence.
        return board.moves[-1].player if board.moves else None
    if x_wins:
        return PLAYER_X
    if o_wins:
        return PLAYER_O
    return None


def evaluate_board(board: Board, player: int) -> float:
    """Score ``board`` from ``player``'s attack/defense perspective."""
    if player not in PLAYERS:
        raise ValueError(f"Unknown player: {player}")
    x_score = 0.0
    o_score = 0.0
    x_wins = False
    o_wins = False
    for line in _iter_lines(board):
        line_x, line_o, line_x_wins, line_o_wins = _line_patterns(line)
        x_score += line_x
        o_score += line_o
        x_wins = x_wins or line_x_wins
        o_wins = o_wins or line_o_wins

    winner = _winner_from_flags(board, x_wins, o_wins)
    if winner is not None:
        return WIN_SCORE if winner == player else -WIN_SCORE

    attack, defense = (
        (x_score, o_score) if player == PLAYER_X else (o_score, x_score)
    )
    non_terminal = attack - DEFENSE_WEIGHT * defense
    return max(-WIN_SCORE + 1.0, min(WIN_SCORE - 1.0, non_terminal))


def _validate_candidate(board: Board, move: Move) -> None:
    row, col = move
    if not board.in_bounds(row, col) or board.cells[row][col] != EMPTY:
        raise ValueError(f"Move must name an empty in-bounds cell: {move}")


def _candidate_lines(board: Board, move: Move) -> Iterator[list[int]]:
    """Yield the four maximal axes whose scores can change at ``move``."""
    row, col = move
    for row_step, col_step in ((0, 1), (1, 0), (1, 1), (1, -1)):
        start_row, start_col = row, col
        while board.in_bounds(start_row - row_step, start_col - col_step):
            start_row -= row_step
            start_col -= col_step

        line: list[int] = []
        scan_row, scan_col = start_row, start_col
        while board.in_bounds(scan_row, scan_col):
            line.append(board.cells[scan_row][scan_col])
            scan_row += row_step
            scan_col += col_step
        yield line


def _candidate_axis_scores(board: Board, move: Move) -> tuple[float, float]:
    x_score = 0.0
    o_score = 0.0
    for line in _candidate_lines(board, move):
        line_x, line_o, _, _ = _line_patterns(line)
        x_score += line_x
        o_score += line_o
    return x_score, o_score


def _player_score(scores: tuple[float, float], player: int) -> float:
    return scores[0] if player == PLAYER_X else scores[1]


def _local_density(board: Board, move: Move, radius: int = 2) -> int:
    row, col = move
    return sum(
        board.cells[near_row][near_col] != EMPTY
        for near_row in range(max(0, row - radius), min(board.size, row + radius + 1))
        for near_col in range(max(0, col - radius), min(board.size, col + radius + 1))
        if (near_row, near_col) != move
    )


def score_move(board: Board, move: Move, player: int) -> float:
    """Score a legal move by attack, prevented threat, locality, and centrality."""
    if player not in PLAYERS:
        raise ValueError(f"Unknown player: {player}")
    _validate_candidate(board, move)

    opposing_player = opponent(player)
    before_scores = _candidate_axis_scores(board, move)
    attack_before = _player_score(before_scores, player)
    defense_before = _player_score(before_scores, opposing_player)

    row, col = move
    board.make_move(row, col, player)
    try:
        attack = (
            _player_score(_candidate_axis_scores(board, move), player) - attack_before
        )
        wins = check_win_from(board, row, col)
    finally:
        board.undo_move()
    if wins:
        return WIN_SCORE

    board.make_move(row, col, opposing_player)
    try:
        defense = (
            _player_score(_candidate_axis_scores(board, move), opposing_player)
            - defense_before
        )
        prevents_loss = check_win_from(board, row, col)
    finally:
        board.undo_move()
    if prevents_loss:
        return WIN_SCORE * 0.9

    center = (board.size - 1) / 2
    center_value = max(
        0.0, board.size - (abs(move[0] - center) + abs(move[1] - center))
    )
    density = _local_density(board, move)
    return (
        attack
        + DEFENSE_WEIGHT * defense
        + CENTER_WEIGHT * center_value
        + LOCAL_DENSITY_WEIGHT * density
    )


def rank_moves(board: Board, moves: Iterable[Move], player: int) -> list[CandidateScore]:
    """Return scored moves in descending-score, row-major tie order."""
    ranked = [CandidateScore(move, score_move(board, move, player)) for move in moves]
    ranked.sort(key=lambda candidate: (-candidate.score, candidate.move))
    return ranked


__all__ = ["WIN_SCORE", "evaluate_board", "rank_moves", "score_move"]
