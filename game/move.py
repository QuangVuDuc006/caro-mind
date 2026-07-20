from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Move:
    row: int
    col: int
    player: int

    @property
    def position(self) -> tuple[int, int]:
        return self.row, self.col
