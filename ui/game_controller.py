"""Display-independent match orchestration and semantic controller issues."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Protocol

from ai.factory import create_agent
from ai.models import AIDecision
from analytics.models import MatchRecord, PlayerDescriptor
from config import AI_DIFFICULTIES, DEFAULT_AI_DIFFICULTY, SUPPORTED_BOARD_SIZES
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.errors import GameFinishedError, WrongTurnError
from game.game_state import GameMode, GameResult, GameState

from .ai_coordinator import AICoordinator, AIAgent
from .decision_contract import validate_decision_payload


class IssueKind(str, Enum):
    """Semantic source of a controller issue."""

    AI = "ai"
    MATCH_LOG = "match_log"


class NoticeKind(str, Enum):
    """Semantic source of a successful controller status notice."""

    RESTARTED = "restarted"
    SETUP_UPDATED = "setup_updated"
    MOVE_UNDONE = "move_undone"


@dataclass(frozen=True, slots=True)
class ControllerIssue:
    """User-visible controller failure with explicit recovery semantics."""

    kind: IssueKind
    message: str
    retryable: bool


class MatchLogger(Protocol):
    """Append-only persistence boundary used by the desktop controller."""

    def append(self, record: MatchRecord) -> None:
        """Persist one terminal match."""


def _human_side(value: int | str) -> int:
    if value in (PLAYER_X, "x", "X"):
        return PLAYER_X
    if value in (PLAYER_O, "o", "O"):
        return PLAYER_O
    raise ValueError("human_side must be PLAYER_X, PLAYER_O, 'x', or 'o'")


class GameController:
    """Own match orchestration without depending on Pygame display state."""

    def __init__(
        self,
        *,
        size: int = 15,
        mode: GameMode | str = GameMode.HUMAN_VS_HUMAN,
        human_side: int | str = PLAYER_X,
        difficulty: str = DEFAULT_AI_DIFFICULTY,
        seed: int | None = None,
        coordinator: AICoordinator | None = None,
        agents: Mapping[int, AIAgent] | None = None,
        match_logger: MatchLogger | None = None,
    ) -> None:
        game_mode, side, level = self._validated_setup(
            size, mode, human_side, difficulty, seed
        )
        self.coordinator = coordinator or AICoordinator()
        self._provided_agents = dict(agents or {})
        self.match_logger = match_logger
        self.seed = seed
        self.human_side = side
        self.difficulty = level
        self.state = GameState(size=size, mode=game_mode)
        self.agents: dict[int, AIAgent] = {}
        self.last_decision: AIDecision | None = None
        self.pending_generation: int | None = None
        self.paused = False
        self.status_message = ""
        self.notice: NoticeKind | None = None
        self.issue: ControllerIssue | None = None
        self._terminal_recorded = False
        self._started_at = perf_counter()
        self._ai_nodes = 0
        self._ai_think_seconds = 0.0
        self._ai_max_depth = 0
        self._observed_agent_names: dict[int, str] = {}
        self._closed = False
        self._rebuild_agents()

    @staticmethod
    def _validated_setup(
        size: int,
        mode: GameMode | str,
        human_side: int | str,
        difficulty: str,
        seed: int | None,
    ) -> tuple[GameMode, int, str]:
        if size not in SUPPORTED_BOARD_SIZES:
            supported = ", ".join(str(value) for value in SUPPORTED_BOARD_SIZES)
            raise ValueError(f"size must be one of: {supported}")
        game_mode = GameMode(mode)
        side = _human_side(human_side)
        if not isinstance(difficulty, str):
            raise ValueError("difficulty must be a string")
        level = difficulty.strip().lower()
        if level not in AI_DIFFICULTIES:
            choices = ", ".join(AI_DIFFICULTIES)
            raise ValueError(f"difficulty must be one of: {choices}")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")
        return game_mode, side, level

    @property
    def is_human_turn(self) -> bool:
        if self.state.result is not GameResult.IN_PROGRESS:
            return False
        if self.state.mode is GameMode.HUMAN_VS_HUMAN:
            return True
        return (
            self.state.mode is GameMode.HUMAN_VS_AI
            and self.state.current_player == self.human_side
        )

    @property
    def is_ai_turn(self) -> bool:
        return (
            self.state.result is GameResult.IN_PROGRESS
            and self.state.current_player in self.agents
        )

    @property
    def background_error(self) -> str | None:
        """Compatibility view for callers that display the current issue message."""

        return self.issue.message if self.issue is not None else None

    def apply_human_move(self, row: int, column: int) -> None:
        if not self.is_human_turn:
            raise WrongTurnError("Wait for the AI to finish its turn")
        self._invalidate_pending()
        self.state.make_move(row, column)
        self.last_decision = None
        self.issue = None
        self.status_message = ""
        self.notice = None
        self.record_terminal_if_needed()

    def apply_ai_decision(self, decision: AIDecision) -> None:
        if not self.is_ai_turn:
            raise WrongTurnError("The current turn is not controlled by AI")
        move = validate_decision_payload(decision, self.state)
        row, column = move
        if self.state.board.cells[row][column] != EMPTY:
            raise ValueError(f"AI move is occupied: {move}")

        player = self.state.current_player
        self.state.make_move(row, column)
        self.last_decision = decision
        self.issue = None
        self.status_message = ""
        self.notice = None
        self._observed_agent_names[player] = decision.agent_name
        self._ai_nodes += decision.metrics.nodes
        self._ai_think_seconds += decision.metrics.elapsed_seconds
        self._ai_max_depth = max(self._ai_max_depth, decision.metrics.depth)
        self.record_terminal_if_needed()

    def schedule_ai_if_needed(self) -> bool:
        if (
            self._closed
            or not self.is_ai_turn
            or self.coordinator.pending
            or self.issue is not None
            or (self.state.mode is GameMode.AI_VS_AI and self.paused)
        ):
            return False
        agent = self.agents[self.state.current_player]
        self.pending_generation = self.coordinator.submit(self.state, agent)
        return True

    def poll_ai_result(self) -> bool:
        result = self.coordinator.poll()
        if result is None:
            return False
        if result.generation != self.pending_generation:
            return False
        self.pending_generation = None
        if not self.coordinator.is_current(result):
            return False
        if result.error is not None:
            self.issue = ControllerIssue(
                IssueKind.AI,
                f"AI error · {result.error.exception_type}: {result.error.message}",
                True,
            )
            if self.state.mode is GameMode.AI_VS_AI:
                self.paused = True
            return False
        if result.decision is None:
            self.issue = ControllerIssue(
                IssueKind.AI,
                "AI error · worker returned no decision",
                True,
            )
            if self.state.mode is GameMode.AI_VS_AI:
                self.paused = True
            return False
        try:
            self.apply_ai_decision(result.decision)
        except (TypeError, ValueError, OverflowError) as error:
            self.issue = ControllerIssue(
                IssueKind.AI,
                f"AI error · {error}",
                True,
            )
            if self.state.mode is GameMode.AI_VS_AI:
                self.paused = True
            return False
        return True

    def update(self) -> None:
        if self._closed:
            return
        self.poll_ai_result()
        self.schedule_ai_if_needed()

    def retry_ai(self) -> None:
        if self.issue is None or not self.issue.retryable:
            return
        self.issue = None
        if self.state.mode is GameMode.AI_VS_AI:
            self.paused = False

    def toggle_pause(self) -> None:
        if self.issue is not None and self.issue.retryable:
            self.retry_ai()
            return
        if self.state.mode is not GameMode.AI_VS_AI:
            return
        if self.paused:
            self.paused = False
        else:
            self.paused = True
            self._invalidate_pending()

    def undo(self) -> None:
        if self.state.result is not GameResult.IN_PROGRESS:
            raise GameFinishedError("Restart to play another match after a result")
        self._invalidate_pending()
        count = 1
        if (
            self.state.mode is GameMode.HUMAN_VS_AI
            and self.state.current_player == self.human_side
            and len(self.state.board.moves) >= 2
            and self.state.board.moves[-2].player == self.human_side
            and self.state.board.moves[-1].player != self.human_side
        ):
            count = 2
        count = min(count, len(self.state.board.moves))
        if count == 0:
            self.state.undo_move()
        for _ in range(count):
            self.state.undo_move()
        if self.state.mode is GameMode.AI_VS_AI:
            self.paused = True
        self.last_decision = None
        self.issue = None
        self.status_message = (
            "Last turn removed." if count == 2 else "Last move removed."
        )
        self.notice = NoticeKind.MOVE_UNDONE

    def restart(self) -> None:
        self._invalidate_pending()
        self.state.restart()
        self.last_decision = None
        self.issue = None
        self.status_message = "Match restarted"
        self.notice = NoticeKind.RESTARTED
        self._reset_match_tracking()

    def configure(
        self,
        *,
        mode: GameMode | str,
        size: int,
        human_side: int | str,
        difficulty: str,
    ) -> None:
        game_mode, side, level = self._validated_setup(
            size, mode, human_side, difficulty, self.seed
        )
        self._invalidate_pending()
        self.human_side = side
        self.difficulty = level
        self.state = GameState(size=size, mode=game_mode)
        self.paused = False
        self.last_decision = None
        self.issue = None
        self.status_message = "Setup updated."
        self.notice = NoticeKind.SETUP_UPDATED
        self._reset_match_tracking()
        self._rebuild_agents()

    def record_terminal_if_needed(self) -> None:
        if self.state.result is GameResult.IN_PROGRESS or self._terminal_recorded:
            return
        self._terminal_recorded = True
        if self.match_logger is None:
            return
        try:
            self.match_logger.append(
                MatchRecord(
                    board_size=self.state.board.size,
                    seed=self.seed,
                    player_x=self._player_descriptor(PLAYER_X),
                    player_o=self._player_descriptor(PLAYER_O),
                    result=self.state.result,
                    moves=tuple(move.position for move in self.state.board.moves),
                    duration_seconds=perf_counter() - self._started_at,
                    ai_nodes=self._ai_nodes,
                    ai_think_seconds=self._ai_think_seconds,
                    ai_max_depth=self._ai_max_depth,
                )
            )
        except Exception as error:  # Persistence failures must not break the match.
            self.issue = ControllerIssue(
                IssueKind.MATCH_LOG,
                f"Match log error · {error}",
                False,
            )

    def close(self) -> None:
        self._closed = True
        self.coordinator.close()

    def _invalidate_pending(self) -> None:
        self.coordinator.invalidate()
        self.pending_generation = None

    def _reset_match_tracking(self) -> None:
        self._terminal_recorded = False
        self._started_at = perf_counter()
        self._ai_nodes = 0
        self._ai_think_seconds = 0.0
        self._ai_max_depth = 0
        self._observed_agent_names.clear()

    def _ai_players(self) -> tuple[int, ...]:
        if self.state.mode is GameMode.HUMAN_VS_HUMAN:
            return ()
        if self.state.mode is GameMode.HUMAN_VS_AI:
            return (PLAYER_O if self.human_side == PLAYER_X else PLAYER_X,)
        return PLAYER_X, PLAYER_O

    def _rebuild_agents(self) -> None:
        agents: dict[int, AIAgent] = {}
        for player in self._ai_players():
            if player in self._provided_agents:
                agents[player] = self._provided_agents[player]
                continue
            agent_seed = self.seed
            if agent_seed is not None and player == PLAYER_O:
                agent_seed += 1
            agents[player] = create_agent(self.difficulty, seed=agent_seed)
        self.agents = agents

    def _player_descriptor(self, player: int) -> PlayerDescriptor:
        if player not in self.agents:
            return PlayerDescriptor(kind="human", name="Human")
        agent = self.agents[player]
        return PlayerDescriptor(
            kind="ai",
            name=self.difficulty.title(),
            agent_name=self._observed_agent_names.get(player, type(agent).__name__),
        )


__all__ = [
    "ControllerIssue",
    "GameController",
    "IssueKind",
    "MatchLogger",
    "NoticeKind",
]
