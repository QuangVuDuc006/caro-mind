"""Deterministic legal candidate generation for AI search and scoring."""

from game.board import Board
from game.constants import EMPTY


def generate_candidates(board: Board, radius: int = 1) -> list[tuple[int, int]]:
    """Return empty cells near stones in deterministic row-major order.

    An empty board opens at its center.  When a position has no nearby empty
    cells, return every legal empty cell so callers always retain a playable
    fallback whenever one exists.
    """
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError("radius must be a non-negative integer")
    if board.occupied_count == 0:
        center = board.size // 2
        return [(center, center)]

    candidates: set[tuple[int, int]] = set()
    for row, cells in enumerate(board.cells):
        for col, cell in enumerate(cells):
            if cell == EMPTY:
                continue
            row_start = max(0, row - radius)
            row_stop = min(board.size, row + radius + 1)
            col_start = max(0, col - radius)
            col_stop = min(board.size, col + radius + 1)
            for candidate_row in range(row_start, row_stop):
                for candidate_col in range(col_start, col_stop):
                    if board.cells[candidate_row][candidate_col] == EMPTY:
                        candidates.add((candidate_row, candidate_col))

    if candidates:
        return sorted(candidates)
    return [
        (row, col)
        for row, cells in enumerate(board.cells)
        for col, cell in enumerate(cells)
        if cell == EMPTY
    ]
