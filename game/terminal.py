import argparse

from .constants import EMPTY, PLAYER_O, PLAYER_X
from .errors import GameError
from .game_state import GameResult, GameSnapshot, GameState


STONE_SYMBOLS = {EMPTY: ".", PLAYER_X: "X", PLAYER_O: "O"}


def _board_size(value: str) -> int:
    size = int(value)
    if size < 5:
        raise argparse.ArgumentTypeError("--size must be at least 5")
    return size


def parse_position(value: str, size: int) -> tuple[int, int]:
    parts = value.split()
    if len(parts) != 2:
        raise ValueError("Enter a row and column, for example: 8 9")
    try:
        row, col = (int(part) for part in parts)
    except ValueError as error:
        raise ValueError("Row and column must be integers") from error
    if not 1 <= row <= size or not 1 <= col <= size:
        raise ValueError(f"Row and column must be between 1 and {size}")
    return row - 1, col - 1


def render_board(snapshot: GameSnapshot) -> str:
    field_width = len(str(snapshot.size))
    header = f"{'':>{field_width}} " + " ".join(
        f"{column:>{field_width}}" for column in range(1, snapshot.size + 1)
    )
    rows = [header]
    for row_index, row in enumerate(snapshot.cells, start=1):
        stones = " ".join(f"{STONE_SYMBOLS[cell]:>{field_width}}" for cell in row)
        rows.append(f"{row_index:>{field_width}} {stones}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play a local game of CaroMind")
    parser.add_argument(
        "--size", type=_board_size, default=15, help="board size (minimum: 5)"
    )
    args = parser.parse_args(argv)
    state = GameState(size=args.size)

    print("Enter moves as: row column. Commands: undo, restart, quit.")
    while True:
        snapshot = state.snapshot()
        print(render_board(snapshot))
        if snapshot.result is not GameResult.IN_PROGRESS:
            print(f"Result: {snapshot.result.value}")
        command = input(
            f"Player {'X' if state.current_player == PLAYER_X else 'O'}> "
        ).strip()
        if command.lower() == "quit":
            return
        if command.lower() == "undo":
            try:
                state.undo_move()
            except GameError as error:
                print(error)
            continue
        if command.lower() == "restart":
            state.restart()
            continue
        try:
            row, col = parse_position(command, state.board.size)
            state.make_move(row, col)
        except (GameError, ValueError) as error:
            print(error)


if __name__ == "__main__":
    main()
