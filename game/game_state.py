from dataclasses import dataclass
from enum import Enum

from .board import Board
from .constants import PLAYER_O, PLAYER_X
from .errors import GameFinishedError, WrongTurnError
from .move import Move
from .rules import check_win_from, is_draw, winning_line_from


class GameMode(str, Enum):
    HUMAN_VS_HUMAN = "human_vs_human"
    HUMAN_VS_AI = "human_vs_ai"
    AI_VS_AI = "ai_vs_ai"


class GameResult(str, Enum):
    IN_PROGRESS = "in_progress"
    X_WINS = "x_wins"
    O_WINS = "o_wins"
    DRAW = "draw"


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    size: int
    cells: tuple[tuple[int, ...], ...]
    current_player: int
    result: GameResult
    mode: GameMode
    moves: tuple[Move, ...]
    winning_cells: tuple[tuple[int, int], ...]


class GameState:
    def __init__(
        self, size: int = 15, mode: GameMode = GameMode.HUMAN_VS_HUMAN
    ) -> None:
        self.board = Board(size)
        self.mode = mode
        self.current_player = PLAYER_X
        self.result = GameResult.IN_PROGRESS

    def make_move(self, row: int, col: int, player: int | None = None) -> Move:
        if self.result is not GameResult.IN_PROGRESS:
            raise GameFinishedError("The game has already finished")
        if player is not None and player != self.current_player:
            raise WrongTurnError(f"It is not player {player}'s turn")

        move = self.board.make_move(row, col, self.current_player)
        if check_win_from(self.board, row, col):
            self.result = (
                GameResult.X_WINS
                if self.current_player == PLAYER_X
                else GameResult.O_WINS
            )
        elif is_draw(self.board):
            self.result = GameResult.DRAW
        else:
            self.current_player = (
                PLAYER_O if self.current_player == PLAYER_X else PLAYER_X
            )
        return move

    def undo_move(self) -> Move:
        move = self.board.undo_move()
        self.current_player = move.player
        self.result = GameResult.IN_PROGRESS
        return move

    def restart(self) -> None:
        self.board = Board(self.board.size)
        self.current_player = PLAYER_X
        self.result = GameResult.IN_PROGRESS

    def copy(self) -> "GameState":
        clone = GameState(size=self.board.size, mode=self.mode)
        clone.board = self.board.copy()
        clone.current_player = self.current_player
        clone.result = self.result
        return clone

    def snapshot(self) -> GameSnapshot:
        winning_cells: tuple[tuple[int, int], ...] = ()
        if self.result in (GameResult.X_WINS, GameResult.O_WINS) and self.board.moves:
            last_move = self.board.moves[-1]
            winning_cells = winning_line_from(
                self.board,
                last_move.row,
                last_move.col,
            )
        return GameSnapshot(
            size=self.board.size,
            cells=self.board.key(),
            current_player=self.current_player,
            result=self.result,
            mode=self.mode,
            moves=self.board.moves,
            winning_cells=winning_cells,
        )
