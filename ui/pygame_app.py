"""Responsive Pygame play backed by generation-safe AI orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from time import perf_counter
from typing import Protocol

import pygame

from ai.models import AIDecision, CandidateScore, SearchMetrics
from analytics.evaluation import create_agent
from analytics.match_logger import JsonlMatchLogger
from analytics.models import MatchRecord, PlayerDescriptor
from config import (
    AI_DIFFICULTIES,
    DEFAULT_AI_DIFFICULTY,
    DEFAULT_MATCH_LOG_PATH,
    DEFAULT_WINDOW_SIZE,
    MIN_WINDOW_SIZE,
    SUPPORTED_BOARD_SIZES,
    TARGET_FPS,
)
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.errors import GameError, GameFinishedError, WrongTurnError
from game.game_state import GameMode, GameResult, GameState

from . import theme
from .ai_coordinator import AICoordinator, AIAgent
from .board_renderer import BoardRenderer
from .components import Button, Selector
from .heatmap import normalize_scores
from .layout import BoardGeometry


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
        self.background_error: str | None = None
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

    def apply_human_move(self, row: int, column: int) -> None:
        if not self.is_human_turn:
            raise WrongTurnError("Wait for the AI to finish its turn")
        self._invalidate_pending()
        self.state.make_move(row, column)
        self.last_decision = None
        self.background_error = None
        self.status_message = ""
        self.record_terminal_if_needed()

    def apply_ai_decision(self, decision: AIDecision) -> None:
        if not self.is_ai_turn:
            raise WrongTurnError("The current turn is not controlled by AI")
        if not isinstance(decision, AIDecision):
            raise ValueError("AI must return an AIDecision")
        self._validate_decision_payload(decision)
        move = decision.move
        assert move is not None  # Payload validation narrows the immutable record.
        row, column = move
        if self.state.board.cells[row][column] != EMPTY:
            raise ValueError(f"AI move is occupied: {move}")

        player = self.state.current_player
        self.state.make_move(row, column)
        self.last_decision = decision
        self.background_error = None
        self.status_message = ""
        self._observed_agent_names[player] = decision.agent_name
        self._ai_nodes += decision.metrics.nodes
        self._ai_think_seconds += decision.metrics.elapsed_seconds
        self._ai_max_depth = max(self._ai_max_depth, decision.metrics.depth)
        self.record_terminal_if_needed()

    def schedule_ai_if_needed(self) -> bool:
        if (
            not self.is_ai_turn
            or self.coordinator.pending
            or self.background_error is not None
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
        if self.pending_generation == result.generation:
            self.pending_generation = None
        if not self.coordinator.is_current(result):
            return False
        if result.error is not None:
            self.background_error = (
                f"AI error · {result.error.exception_type}: {result.error.message}"
            )
            if self.state.mode is GameMode.AI_VS_AI:
                self.paused = True
            return False
        if result.decision is None:
            self.background_error = "AI error · worker returned no decision"
            if self.state.mode is GameMode.AI_VS_AI:
                self.paused = True
            return False
        try:
            self.apply_ai_decision(result.decision)
        except (TypeError, ValueError, OverflowError) as error:
            self.background_error = f"AI error · {error}"
            if self.state.mode is GameMode.AI_VS_AI:
                self.paused = True
            return False
        return True

    def update(self) -> None:
        self.poll_ai_result()
        self.schedule_ai_if_needed()

    def retry_ai(self) -> None:
        self.background_error = None
        if self.state.mode is GameMode.AI_VS_AI:
            self.paused = False

    def toggle_pause(self) -> None:
        if self.state.mode is not GameMode.AI_VS_AI:
            if self.background_error is not None:
                self.retry_ai()
            return
        if self.paused:
            self.paused = False
            self.background_error = None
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
        self.background_error = None
        self.status_message = (
            "Last turn removed." if count == 2 else "Last move removed."
        )

    def restart(self) -> None:
        self._invalidate_pending()
        self.state.restart()
        self.last_decision = None
        self.background_error = None
        self.status_message = "A fresh board is ready."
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
        self.background_error = None
        self.status_message = "Setup updated."
        self._reset_match_tracking()
        self._rebuild_agents()

    def record_terminal_if_needed(self) -> None:
        if (
            self.state.result is GameResult.IN_PROGRESS
            or self._terminal_recorded
        ):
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
            self.background_error = f"Match log error · {error}"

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
            return (
                PLAYER_O if self.human_side == PLAYER_X else PLAYER_X,
            )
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

    def _validate_decision_payload(self, decision: AIDecision) -> None:
        selected_move = self._validate_position("move", decision.move)
        self._validate_finite_number("evaluation", decision.evaluation)
        if not isinstance(decision.candidates, tuple):
            raise ValueError("AI decision candidates must be a tuple")
        candidate_positions: set[tuple[int, int]] = set()
        selected_scores: list[float | int] = []
        for index, candidate in enumerate(decision.candidates):
            if not isinstance(candidate, CandidateScore):
                raise ValueError(f"AI candidate {index} must be a CandidateScore")
            position = self._validate_position(
                f"candidate {index} move", candidate.move
            )
            if position in candidate_positions:
                raise ValueError(f"AI candidate moves must be unique: {position}")
            candidate_positions.add(position)
            row, column = position
            if self.state.board.cells[row][column] != EMPTY:
                raise ValueError(f"AI candidate move is occupied: {position}")
            self._validate_finite_number(f"candidate {index} score", candidate.score)
            if position == selected_move:
                selected_scores.append(candidate.score)
        if len(selected_scores) != 1:
            raise ValueError("AI selected move must appear exactly once in candidates")
        if selected_scores[0] != decision.evaluation:
            raise ValueError("AI selected candidate score must match evaluation")

        metrics = decision.metrics
        if not isinstance(metrics, SearchMetrics):
            raise ValueError("AI decision metrics must be SearchMetrics")
        for field in ("depth", "nodes", "prunes", "table_hits"):
            value = getattr(metrics, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"metrics.{field} must be a non-negative integer")
        self._validate_finite_number(
            "metrics.elapsed_seconds",
            metrics.elapsed_seconds,
            nonnegative=True,
        )

        if not isinstance(decision.principal_variation, tuple):
            raise ValueError("AI principal variation must be a tuple")
        if not decision.principal_variation:
            raise ValueError("AI principal variation must not be empty")
        if decision.principal_variation[0] != selected_move:
            raise ValueError("AI principal variation must begin with selected move")
        variation_state = self.state.copy()
        for index, position in enumerate(decision.principal_variation):
            row, column = self._validate_position(
                f"principal variation {index}", position
            )
            if variation_state.result is not GameResult.IN_PROGRESS:
                raise ValueError(
                    "AI principal variation cannot continue after a terminal move"
                )
            if variation_state.board.cells[row][column] != EMPTY:
                raise ValueError(
                    f"AI principal variation move is occupied: {(row, column)}"
                )
            variation_state.make_move(row, column)
        if not isinstance(decision.agent_name, str) or not decision.agent_name.strip():
            raise ValueError("AI agent_name must be a non-empty string")

    def _validate_position(
        self,
        name: str,
        position: object,
    ) -> tuple[int, int]:
        if (
            not isinstance(position, tuple)
            or len(position) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in position
            )
        ):
            raise ValueError(f"AI {name} must be an integer coordinate tuple")
        row, column = position
        if not self.state.board.in_bounds(row, column):
            raise ValueError(f"AI {name} is out of bounds: {position}")
        return row, column

    @staticmethod
    def _validate_finite_number(
        name: str,
        value: object,
        *,
        nonnegative: bool = False,
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            qualifier = "finite non-negative" if nonnegative else "finite"
            raise ValueError(f"{name} must be a {qualifier} number")
        try:
            normalized = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            qualifier = "finite non-negative" if nonnegative else "finite"
            raise ValueError(f"{name} must be a {qualifier} number") from error
        if not isfinite(normalized) or (nonnegative and normalized < 0):
            qualifier = "finite non-negative" if nonnegative else "finite"
            raise ValueError(f"{name} must be a {qualifier} number")
        return normalized


class PygameApp(GameController):
    """Own the desktop event loop while delegating all rules to ``GameState``."""

    def __init__(
        self,
        size: int = 15,
        mode: GameMode | str = GameMode.HUMAN_VS_HUMAN,
        seed: int | None = None,
        human_side: int | str = PLAYER_X,
        difficulty: str = DEFAULT_AI_DIFFICULTY,
        coordinator: AICoordinator | None = None,
        agents: Mapping[int, AIAgent] | None = None,
        match_logger: MatchLogger | None = None,
    ) -> None:
        desktop_logger = (
            match_logger
            if match_logger is not None
            else JsonlMatchLogger(DEFAULT_MATCH_LOG_PATH)
        )
        super().__init__(
            size=size,
            mode=mode,
            human_side=human_side,
            difficulty=difficulty,
            seed=seed,
            coordinator=coordinator,
            agents=agents,
            match_logger=desktop_logger,
        )

        pygame.init()
        pygame.display.set_caption("CaroMind AI")
        self.screen = pygame.display.set_mode(DEFAULT_WINDOW_SIZE, pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.running = True
        self.hover_cell: tuple[int, int] | None = None
        self.renderer = BoardRenderer()
        self.heatmap_enabled = True
        self.current_heatmap: dict[tuple[int, int], float] = {}

        self.title_font = pygame.font.SysFont(theme.FONT_NAME, 32, bold=True)
        self.heading_font = pygame.font.SysFont(theme.FONT_NAME, 19, bold=True)
        self.body_font = pygame.font.SysFont(theme.FONT_NAME, 16)
        self.small_font = pygame.font.SysFont(theme.FONT_NAME, 13)

        self.geometry = BoardGeometry(0, 0, 1, size)
        self.panel_rect = pygame.Rect(0, 0, 1, 1)
        self.mode_button = Selector(pygame.Rect(0, 0, 1, 1), "Mode", "")
        self.size_button = Selector(pygame.Rect(0, 0, 1, 1), "Board", "")
        self.side_button = Selector(pygame.Rect(0, 0, 1, 1), "Human", "")
        self.difficulty_button = Selector(
            pygame.Rect(0, 0, 1, 1), "AI level", ""
        )
        self.heatmap_button = Button(pygame.Rect(0, 0, 1, 1), "Heatmap on")
        self.pause_button = Button(pygame.Rect(0, 0, 1, 1), "Pause AI")
        self.restart_button = Button(pygame.Rect(0, 0, 1, 1), "Restart", accent=True)
        self.undo_button = Button(pygame.Rect(0, 0, 1, 1), "Undo")
        self._sync_control_labels()
        self._reflow(*self.screen.get_size())

    def _reflow(self, width: int, height: int) -> None:
        margin = max(18, min(32, round(min(width, height) * 0.04)))
        panel_width = max(315, min(390, round(width * 0.32)))
        board_pixels = max(
            200,
            min(height - 2 * margin, width - panel_width - 3 * margin),
        )
        board_left = margin
        board_top = (height - board_pixels) // 2
        self.geometry = BoardGeometry(
            left=board_left,
            top=board_top,
            pixels=board_pixels,
            size=self.state.board.size,
        )

        panel_left = board_left + board_pixels + margin
        self.panel_rect = pygame.Rect(
            panel_left,
            margin,
            max(210, width - panel_left - margin),
            height - 2 * margin,
        )
        inner_left = self.panel_rect.left + 18
        inner_width = self.panel_rect.width - 36
        gap = 8
        column_width = (inner_width - gap) // 2

        selector_top = self.panel_rect.top + 69
        selectors = (
            self.mode_button,
            self.size_button,
            self.side_button,
            self.difficulty_button,
        )
        for index, selector in enumerate(selectors):
            row, column = divmod(index, 2)
            selector.rect = pygame.Rect(
                inner_left + column * (column_width + gap),
                selector_top + row * 50,
                column_width,
                42,
            )

        control_top = self.panel_rect.bottom - 96
        controls = (
            self.heatmap_button,
            self.pause_button,
            self.undo_button,
            self.restart_button,
        )
        for index, button in enumerate(controls):
            row, column = divmod(index, 2)
            button.rect = pygame.Rect(
                inner_left + column * (column_width + gap),
                control_top + row * 48,
                column_width,
                40,
            )

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type == pygame.VIDEORESIZE:
            width = max(MIN_WINDOW_SIZE[0], event.w)
            height = max(MIN_WINDOW_SIZE[1], event.h)
            self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
            self._reflow(width, height)
            self.hover_cell = None
            return
        if event.type == pygame.MOUSEMOTION:
            self.hover_cell = (
                self.geometry.cell_at(*event.pos) if self.is_human_turn else None
            )
            return
        if event.type != pygame.MOUSEBUTTONUP or event.button != 1:
            return

        if self.mode_button.contains(event.pos):
            self._cycle_setup("mode")
            return
        if self.size_button.contains(event.pos):
            self._cycle_setup("size")
            return
        if self.side_button.contains(event.pos):
            self._cycle_setup("side")
            return
        if self.difficulty_button.contains(event.pos):
            self._cycle_setup("difficulty")
            return
        if self.heatmap_button.contains(event.pos):
            self.heatmap_enabled = not self.heatmap_enabled
            self._sync_control_labels()
            return
        if self.pause_button.contains(event.pos):
            self.toggle_pause()
            self._sync_control_labels()
            return
        if self.restart_button.contains(event.pos):
            self.restart()
            self.hover_cell = None
            self._sync_control_labels()
            return
        if self.undo_button.contains(event.pos):
            try:
                self.undo()
            except GameError:
                self.status_message = "There is no move to undo yet."
            self._sync_control_labels()
            return

        cell = self.geometry.cell_at(*event.pos)
        if cell is None:
            return
        try:
            self.apply_human_move(*cell)
        except GameError as error:
            self.status_message = str(error)
        self._sync_control_labels()

    def render(self) -> None:
        self.screen.fill(theme.BACKGROUND)
        snapshot = self.state.snapshot()
        self.current_heatmap = self._decision_heatmap()
        self.renderer.draw(
            self.screen,
            snapshot,
            self.geometry,
            hover_cell=self.hover_cell if self.is_human_turn else None,
            heatmap=self.current_heatmap if self.heatmap_enabled else None,
        )
        self._draw_panel(snapshot)
        pygame.display.flip()

    def _draw_panel(self, snapshot) -> None:
        pygame.draw.rect(self.screen, theme.SURFACE, self.panel_rect, border_radius=18)
        pygame.draw.rect(
            self.screen,
            theme.BORDER,
            self.panel_rect,
            width=1,
            border_radius=18,
        )
        x = self.panel_rect.left + 18
        y = self.panel_rect.top + 17
        mark = pygame.Rect(x, y + 3, 8, 26)
        pygame.draw.rect(self.screen, theme.ACCENT, mark, border_radius=5)
        title = self.title_font.render("CaroMind", True, theme.TEXT)
        self.screen.blit(title, (x + 17, y - 2))
        subtitle = self.small_font.render("LOCAL PLAY / AI LAB", True, theme.TEXT_MUTED)
        self.screen.blit(subtitle, (x + 18, y + 36))

        mouse_position = pygame.mouse.get_pos()
        for selector in (
            self.mode_button,
            self.size_button,
            self.side_button,
            self.difficulty_button,
        ):
            selector.draw(
                self.screen,
                self.small_font,
                self.small_font,
                mouse_position,
            )

        status_rect = pygame.Rect(
            x,
            self.panel_rect.top + 170,
            self.panel_rect.width - 36,
            76,
        )
        pygame.draw.rect(self.screen, theme.SURFACE_RAISED, status_rect, border_radius=14)
        eyebrow = self.small_font.render("MATCH STATUS", True, theme.TEXT_MUTED)
        self.screen.blit(eyebrow, (status_rect.left + 13, status_rect.top + 9))
        status, status_color = self._status(snapshot)
        status_text = self.heading_font.render(status, True, status_color)
        self.screen.blit(status_text, (status_rect.left + 13, status_rect.top + 29))
        detail_color = theme.ERROR if self.background_error else theme.TEXT_MUTED
        self._draw_fitted_text(
            self._status_detail(snapshot),
            self.small_font,
            detail_color,
            status_rect.left + 13,
            status_rect.top + 53,
            status_rect.width - 26,
        )

        analytics_rect = pygame.Rect(
            x,
            status_rect.bottom + 10,
            self.panel_rect.width - 36,
            max(1, self.heatmap_button.rect.top - status_rect.bottom - 20),
        )
        self._draw_analytics(analytics_rect)

        self._sync_control_labels()
        self.heatmap_button.draw(self.screen, self.small_font, mouse_position)
        self.pause_button.draw(self.screen, self.small_font, mouse_position)
        self.undo_button.draw(self.screen, self.body_font, mouse_position)
        self.restart_button.draw(self.screen, self.body_font, mouse_position)

    def analytics_lines(self) -> tuple[str, ...]:
        decision = self.last_decision
        if decision is None:
            message = "AI thinking..." if self.coordinator.pending else "No AI decision yet."
            return (message,)
        metrics = decision.metrics
        move = self._coordinate(decision.move)
        pv = " > ".join(
            self._coordinate(position) for position in decision.principal_variation
        )
        candidates = sorted(
            decision.candidates,
            key=lambda candidate: (-candidate.score, candidate.move),
        )[:5]
        lines = [
            f"Selected {move}  |  Eval {decision.evaluation:+.2f}",
            f"Depth {metrics.depth}  |  Nodes {metrics.nodes:,}",
            f"Prunes {metrics.prunes:,}  |  Table hits {metrics.table_hits:,}",
            f"Elapsed {metrics.elapsed_seconds * 1000:.1f} ms",
            f"PV {pv or '--'}",
            "Top candidates",
        ]
        lines.extend(
            f"#{rank}  {self._coordinate(candidate.move)}  {candidate.score:+.2f}"
            for rank, candidate in enumerate(candidates, start=1)
        )
        return tuple(lines)

    def _draw_analytics(self, rect: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, theme.SURFACE_RAISED, rect, border_radius=12)
        pygame.draw.rect(self.screen, theme.BORDER, rect, width=1, border_radius=12)
        title = "AI ANALYTICS"
        if self.background_error:
            title += " / ACTION NEEDED"
        heading = self.small_font.render(title, True, theme.TEXT_MUTED)
        self.screen.blit(heading, (rect.left + 12, rect.top + 9))
        line_height = 14
        line_y = rect.top + 25
        for line in self.analytics_lines():
            if line_y + line_height > rect.bottom - 5:
                break
            color = theme.ACCENT if line == "Top candidates" else theme.TEXT
            self._draw_fitted_text(
                line,
                self.small_font,
                color,
                rect.left + 12,
                line_y,
                rect.width - 24,
            )
            line_y += line_height

    def _draw_fitted_text(
        self,
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        x: int,
        y: int,
        maximum_width: int,
    ) -> None:
        fitted = text
        if font.size(fitted)[0] > maximum_width:
            while fitted and font.size(f"{fitted}...")[0] > maximum_width:
                fitted = fitted[:-1]
            fitted = f"{fitted}..." if fitted else ""
        self.screen.blit(font.render(fitted, True, color), (x, y))

    def _status_detail(self, snapshot) -> str:
        if self.background_error:
            return self.background_error
        if self.coordinator.pending:
            return "AI is thinking in the background."
        if self.paused and self.state.mode is GameMode.AI_VS_AI:
            return "AI match paused. Resume when ready."
        return self.status_message or self._last_move_text(snapshot)

    def _decision_heatmap(self) -> dict[tuple[int, int], float]:
        if self.last_decision is None:
            return {}
        return normalize_scores(
            {
                candidate.move: candidate.score
                for candidate in self.last_decision.candidates
            }
        )

    def _cycle_setup(self, field: str) -> None:
        mode = self.state.mode
        size = self.state.board.size
        side = self.human_side
        difficulty = self.difficulty
        if field == "mode":
            mode = self._next_value(mode, tuple(GameMode))
        elif field == "size":
            size = self._next_value(size, SUPPORTED_BOARD_SIZES)
        elif field == "side":
            side = self._next_value(side, (PLAYER_X, PLAYER_O))
        elif field == "difficulty":
            difficulty = self._next_value(difficulty, AI_DIFFICULTIES)
        else:
            raise ValueError(f"unknown setup field: {field}")
        self.configure(
            mode=mode,
            size=size,
            human_side=side,
            difficulty=difficulty,
        )
        self.hover_cell = None
        self.current_heatmap = {}
        self._sync_control_labels()
        self._reflow(*self.screen.get_size())

    def _sync_control_labels(self) -> None:
        self.mode_button.value = self._mode_label(self.state.mode)
        self.size_button.value = f"{self.state.board.size} x {self.state.board.size}"
        self.side_button.value = "X (first)" if self.human_side == PLAYER_X else "O"
        self.difficulty_button.value = self.difficulty.title()
        self.side_button.enabled = self.state.mode is GameMode.HUMAN_VS_AI
        self.difficulty_button.enabled = self.state.mode is not GameMode.HUMAN_VS_HUMAN
        self.heatmap_button.label = (
            "Heatmap on" if self.heatmap_enabled else "Heatmap off"
        )
        self.pause_button.enabled = (
            self.state.mode is GameMode.AI_VS_AI or self.background_error is not None
        )
        if self.background_error is not None:
            self.pause_button.label = "Retry AI"
        else:
            self.pause_button.label = "Resume AI" if self.paused else "Pause AI"
        self.undo_button.enabled = (
            bool(self.state.board.moves)
            and self.state.result is GameResult.IN_PROGRESS
        )

    @staticmethod
    def _next_value(value, values):
        index = values.index(value)
        return values[(index + 1) % len(values)]

    @staticmethod
    def _coordinate(move: tuple[int, int] | None) -> str:
        if move is None:
            return "--"
        return f"{move[0] + 1},{move[1] + 1}"

    @staticmethod
    def _status(snapshot) -> tuple[str, tuple[int, int, int]]:
        if snapshot.result is GameResult.X_WINS:
            return "X wins", theme.ACCENT
        if snapshot.result is GameResult.O_WINS:
            return "O wins", theme.ACCENT
        if snapshot.result is GameResult.DRAW:
            return "Draw", theme.TEXT
        player = "X" if snapshot.current_player == PLAYER_X else "O"
        return f"{player} to move", theme.TEXT

    @staticmethod
    def _last_move_text(snapshot) -> str:
        if not snapshot.moves:
            return "X opens the game."
        row, col = snapshot.moves[-1].position
        return f"Last move · row {row + 1}, column {col + 1}"

    @staticmethod
    def _mode_label(mode: GameMode) -> str:
        return {
            GameMode.HUMAN_VS_HUMAN: "Human vs Human",
            GameMode.HUMAN_VS_AI: "Human vs AI",
            GameMode.AI_VS_AI: "AI vs AI",
        }[mode]

    def run(self) -> None:
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.update()
                self.render()
                self.clock.tick(TARGET_FPS)
        finally:
            self.close()

    def close(self) -> None:
        self.running = False
        super().close()
        pygame.quit()
