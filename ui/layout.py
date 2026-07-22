"""Display-independent board coordinate calculations."""

from bisect import bisect_right
from dataclasses import dataclass

Point = tuple[int, int]
CellRect = tuple[int, int, int, int]
Line = tuple[Point, Point]


@dataclass(frozen=True, slots=True)
class BoardGeometry:
    """Map between board cells and a square pixel region."""

    left: int
    top: int
    pixels: int
    size: int

    def __post_init__(self) -> None:
        if self.pixels <= 0:
            raise ValueError("pixels must be positive")
        if self.size <= 0:
            raise ValueError("size must be positive")

    @property
    def cell_size(self) -> float:
        return self.pixels / self.size

    def is_cell_inside_board(self, row: int, column: int) -> bool:
        return 0 <= row < self.size and 0 <= column < self.size

    def cell_to_center(self, row: int, column: int) -> Point:
        if not self.is_cell_inside_board(row, column):
            raise ValueError(f"cell is outside board: ({row}, {column})")
        return (
            round(self.left + (column + 0.5) * self.cell_size),
            round(self.top + (row + 0.5) * self.cell_size),
        )

    def cell_to_rect(self, row: int, column: int) -> CellRect:
        if not self.is_cell_inside_board(row, column):
            raise ValueError(f"cell is outside board: ({row}, {column})")
        left = round(self.left + column * self.cell_size)
        top = round(self.top + row * self.cell_size)
        right = round(self.left + (column + 1) * self.cell_size)
        bottom = round(self.top + (row + 1) * self.cell_size)
        return left, top, right - left, bottom - top

    def point_to_cell(self, pointer_x: int, pointer_y: int) -> tuple[int, int] | None:
        if not (
            self.left <= pointer_x < self.left + self.pixels
            and self.top <= pointer_y < self.top + self.pixels
        ):
            return None
        horizontal_boundaries = tuple(
            round(self.left + index * self.cell_size) for index in range(self.size + 1)
        )
        vertical_boundaries = tuple(
            round(self.top + index * self.cell_size) for index in range(self.size + 1)
        )
        column = bisect_right(horizontal_boundaries, pointer_x) - 1
        row = bisect_right(vertical_boundaries, pointer_y) - 1
        return row, column

    def grid_lines(self) -> tuple[tuple[Line, ...], tuple[Line, ...]]:
        right = self.left + self.pixels
        bottom = self.top + self.pixels
        vertical = tuple(
            (
                (round(self.left + index * self.cell_size), self.top),
                (round(self.left + index * self.cell_size), bottom),
            )
            for index in range(self.size + 1)
        )
        horizontal = tuple(
            (
                (self.left, round(self.top + index * self.cell_size)),
                (right, round(self.top + index * self.cell_size)),
            )
            for index in range(self.size + 1)
        )
        return vertical, horizontal

    def cell_center(self, row: int, col: int) -> Point:
        """Compatibility alias for the original public geometry API."""
        return self.cell_to_center(row, col)

    def cell_at(self, x: int, y: int) -> tuple[int, int] | None:
        """Compatibility alias for the original public geometry API."""
        return self.point_to_cell(x, y)
