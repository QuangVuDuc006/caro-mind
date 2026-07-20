"""Display-independent board coordinate calculations."""

from dataclasses import dataclass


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

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        return (
            round(self.left + (col + 0.5) * self.cell_size),
            round(self.top + (row + 0.5) * self.cell_size),
        )

    def cell_at(self, x: int, y: int) -> tuple[int, int] | None:
        if not (
            self.left <= x < self.left + self.pixels
            and self.top <= y < self.top + self.pixels
        ):
            return None
        col = int((x - self.left) / self.cell_size)
        row = int((y - self.top) / self.cell_size)
        return row, col
