"""Responsive Pygame play backed by generation-safe AI orchestration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from math import pi, sin

import pygame

from analytics.match_logger import JsonlMatchLogger
from config import (
    AI_DIFFICULTIES,
    DEFAULT_AI_DIFFICULTY,
    DEFAULT_MATCH_LOG_PATH,
    DEFAULT_WINDOW_SIZE,
    MIN_NARROW_WINDOW_HEIGHT,
    MIN_WINDOW_SIZE,
    SUPPORTED_BOARD_SIZES,
    TARGET_FPS,
)
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.errors import GameError
from game.game_state import GameMode, GameResult

from . import theme
from .ai_coordinator import AICoordinator, AIAgent
from .app_layout import AppLayout, calculate_app_layout
from .board_renderer import BoardRenderer
from .components import Button, Selector
from .control_panel import ControlAction, ControlPanel, ControlViewState
from .game_controller import GameController, MatchLogger
from .presentation import (
    AnalysisView,
    StatusTone,
    coordinate,
    decision_heatmap,
    derive_analysis_view,
    derive_status_view,
    format_evaluation,
    last_move_text,
    mode_label,
)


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
        self.analytics_expanded = False
        self.pointer_is_playable = False
        self.reduced_motion = os.environ.get("CAROMIND_REDUCED_MOTION") == "1"
        self._rendered_move_count = 0
        self._move_animation_started = 0

        self.title_font = pygame.font.SysFont(theme.FONT_NAME, 30, bold=True)
        self.heading_font = pygame.font.SysFont(theme.FONT_NAME, 19, bold=True)
        self.body_font = pygame.font.SysFont(theme.FONT_NAME, 15)
        self.small_font = pygame.font.SysFont(theme.FONT_NAME, 12)
        self.metric_font = pygame.font.SysFont(theme.FONT_MONO, 14, bold=True)

        self.control_panel = ControlPanel()
        self._layout: AppLayout | None = None
        self._reflow(*self.screen.get_size())

    def _reflow(self, width: int, height: int) -> None:
        self._layout = calculate_app_layout(
            width,
            height,
            board_size=self.state.board.size,
            analytics_expanded=self.analytics_expanded,
        )
        self.control_panel.apply_layout(self._layout)
        self._sync_control_labels()

    @property
    def layout(self) -> AppLayout:
        assert self._layout is not None
        return self._layout

    @property
    def geometry(self):
        return self.layout.geometry

    @property
    def panel_rect(self) -> pygame.Rect:
        return pygame.Rect(self.layout.panel_rect)

    @property
    def analytics_rect(self) -> pygame.Rect:
        return pygame.Rect(self.layout.analytics_rect)

    @property
    def is_narrow_layout(self) -> bool:
        return self.layout.is_narrow

    @property
    def controls_collapsed_for_analysis(self) -> bool:
        return self.layout.controls_collapsed

    @property
    def mode_button(self) -> Selector:
        return self.control_panel.mode_button

    @property
    def size_button(self) -> Selector:
        return self.control_panel.size_button

    @property
    def side_button(self) -> Selector:
        return self.control_panel.side_button

    @property
    def difficulty_button(self) -> Selector:
        return self.control_panel.difficulty_button

    @property
    def heatmap_button(self) -> Button:
        return self.control_panel.heatmap_button

    @property
    def pause_button(self) -> Button:
        return self.control_panel.pause_button

    @property
    def undo_button(self) -> Button:
        return self.control_panel.undo_button

    @property
    def restart_button(self) -> Button:
        return self.control_panel.restart_button

    @property
    def analytics_button(self) -> Button:
        return self.control_panel.analytics_button

    @property
    def focusable_controls(self) -> tuple[Selector | Button, ...]:
        return self.control_panel.visible_controls

    def _set_focus(self, index: int) -> None:
        controls = self.focusable_controls
        if not controls:
            self.control_panel.clear_focus()
            return
        self.control_panel.focus_control(controls[index % len(controls)])

    def _move_focus(self, step: int) -> None:
        self.control_panel.move_focus(step)

    def _activate_control(self, control: Selector | Button) -> None:
        if not control.enabled or not control.visible:
            return
        self.control_panel.focus_control(control)
        action = self.control_panel.focused_action
        if action is not None:
            self._execute_action(action)

    def _execute_action(self, action: ControlAction) -> None:
        if action is ControlAction.MODE:
            self._cycle_setup("mode")
        elif action is ControlAction.SIZE:
            self._cycle_setup("size")
        elif action is ControlAction.SIDE:
            self._cycle_setup("side")
        elif action is ControlAction.DIFFICULTY:
            self._cycle_setup("difficulty")
        elif action is ControlAction.HEATMAP:
            self.heatmap_enabled = not self.heatmap_enabled
        elif action is ControlAction.PAUSE:
            self.toggle_pause()
        elif action is ControlAction.RESTART:
            self.restart()
            self.hover_cell = None
        elif action is ControlAction.UNDO:
            try:
                self.undo()
            except GameError:
                self.status_message = "There is no move to undo yet."
        elif action is ControlAction.ANALYTICS:
            self.analytics_expanded = not self.analytics_expanded
            self._reflow(*self.screen.get_size())
        self._sync_control_labels()

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type == pygame.VIDEORESIZE:
            width = max(MIN_WINDOW_SIZE[0], event.w)
            minimum_height = (
                MIN_NARROW_WINDOW_HEIGHT if width < 760 else MIN_WINDOW_SIZE[1]
            )
            height = max(minimum_height, event.h)
            self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
            self._reflow(width, height)
            self.hover_cell = None
            self._set_pointer_cursor(False)
            return
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_TAB:
                step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                self._move_focus(step)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                action = self.control_panel.activate_focused()
                if action is not None:
                    self._execute_action(action)
            elif event.key == pygame.K_ESCAPE and self.analytics_expanded:
                self.analytics_expanded = False
                self._reflow(*self.screen.get_size())
                self._sync_control_labels()
            return
        if event.type == pygame.MOUSEMOTION:
            cell = (
                self.geometry.point_to_cell(*event.pos) if self.is_human_turn else None
            )
            playable = (
                cell is not None and self.state.board.cells[cell[0]][cell[1]] == EMPTY
            )
            self.hover_cell = cell if playable else None
            self._set_pointer_cursor(playable)
            return
        if event.type != pygame.MOUSEBUTTONUP or event.button != 1:
            return

        action = self.control_panel.action_at(event.pos)
        if action is not None:
            self.control_panel.focus(action)
            self._execute_action(action)
            return

        cell = self.geometry.point_to_cell(*event.pos)
        if cell is None:
            return
        try:
            self.apply_human_move(*cell)
            self._set_pointer_cursor(False)
        except GameError as error:
            self.status_message = str(error)
        self._sync_control_labels()

    def _set_pointer_cursor(self, playable: bool) -> None:
        if self.pointer_is_playable == playable:
            return
        self.pointer_is_playable = playable
        cursor = pygame.SYSTEM_CURSOR_HAND if playable else pygame.SYSTEM_CURSOR_ARROW
        try:
            pygame.mouse.set_cursor(cursor)
        except pygame.error:
            pass

    def render(self) -> None:
        self.screen.fill(theme.BACKGROUND)
        snapshot = self.state.snapshot()
        if len(snapshot.moves) != self._rendered_move_count:
            self._rendered_move_count = len(snapshot.moves)
            self._move_animation_started = pygame.time.get_ticks()
        self.current_heatmap = decision_heatmap(self.last_decision)
        self.renderer.draw(
            self.screen,
            snapshot,
            self.geometry,
            hover_cell=self.hover_cell if self.is_human_turn else None,
            heatmap=self.current_heatmap if self.heatmap_enabled else None,
            preview_player=snapshot.current_player if self.is_human_turn else None,
            move_progress=self._move_progress(),
        )
        self._draw_panel(snapshot)
        pygame.display.flip()

    def _move_progress(self) -> float:
        if self.reduced_motion or self._rendered_move_count == 0:
            return 1.0
        elapsed = pygame.time.get_ticks() - self._move_animation_started
        linear = max(0.0, min(1.0, elapsed / theme.TRANSITION_MS))
        return 1.0 - (1.0 - linear) ** 3

    def _draw_panel(self, snapshot) -> None:
        pygame.draw.rect(
            self.screen,
            theme.SURFACE,
            self.panel_rect,
            border_radius=theme.RADIUS_PANEL,
        )
        pygame.draw.rect(
            self.screen,
            theme.BORDER,
            self.panel_rect,
            width=1,
            border_radius=theme.RADIUS_PANEL,
        )
        padding = self.layout.padding
        x = self.panel_rect.left + padding
        y = self.panel_rect.top + 11
        mark = pygame.Rect(x, y + 4, 5, 24)
        pygame.draw.rect(self.screen, theme.ACCENT, mark, border_radius=3)
        title = self.title_font.render("CaroMind", True, theme.TEXT)
        self.screen.blit(title, (x + 13, y - 3))
        subtitle = self.small_font.render(
            "Caro with a thinking partner", True, theme.TEXT_MUTED
        )
        self.screen.blit(subtitle, (x + 14, y + 28))

        mouse_position = pygame.mouse.get_pos()
        self._sync_control_labels()
        status_rect = pygame.Rect(self.layout.status_rect)
        pygame.draw.rect(
            self.screen,
            theme.SURFACE_SOFT,
            status_rect,
            border_radius=12,
        )
        status_view = self._status_view(snapshot)
        status_color = self._tone_color(status_view.tone)
        indicator_width = 4
        if self.coordinator.pending and not self.reduced_motion:
            phase = (sin(pygame.time.get_ticks() / 520 * pi) + 1.0) / 2.0
            indicator_width = 4 + round(phase * 2)
        pygame.draw.rect(
            self.screen,
            status_color,
            pygame.Rect(
                status_rect.left,
                status_rect.top + 10,
                indicator_width,
                status_rect.height - 20,
            ),
            border_radius=3,
        )
        status_text = self.heading_font.render(status_view.title, True, status_color)
        self.screen.blit(status_text, (status_rect.left + 14, status_rect.top + 10))
        detail_color = self._tone_color(status_view.detail_tone)
        self._draw_fitted_text(
            status_view.detail,
            self.small_font,
            detail_color,
            status_rect.left + 14,
            status_rect.top + 38,
            status_rect.width - 28,
        )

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

        self.heatmap_button.draw(self.screen, self.small_font, mouse_position)
        self.pause_button.draw(self.screen, self.small_font, mouse_position)
        self.undo_button.draw(self.screen, self.body_font, mouse_position)
        self.restart_button.draw(self.screen, self.body_font, mouse_position)
        self.analytics_button.draw(self.screen, self.small_font, mouse_position)
        analysis_view = self._analysis_view()
        if self.analytics_expanded:
            self._draw_analytics(self.analytics_rect, analysis_view)
        else:
            self._draw_analysis_summary(self.analytics_rect, analysis_view)

    def analytics_lines(self) -> tuple[str, ...]:
        return self._analysis_view().lines

    def _draw_analysis_summary(
        self,
        rect: pygame.Rect,
        view: AnalysisView,
    ) -> None:
        if rect.height < 18:
            return
        pygame.draw.line(
            self.screen,
            theme.BORDER,
            (rect.left, rect.top),
            (rect.right, rect.top),
        )
        self._draw_fitted_text(
            view.summary,
            self.small_font,
            theme.TEXT_MUTED,
            rect.left,
            rect.top + 10,
            rect.width,
        )

    def _draw_analytics(self, rect: pygame.Rect, view: AnalysisView) -> None:
        if rect.height < 24:
            return
        pygame.draw.rect(
            self.screen,
            theme.SURFACE_SOFT,
            rect,
            border_radius=12,
        )
        heading = self.body_font.render(view.title, True, theme.TEXT)
        self.screen.blit(heading, (rect.left + 12, rect.top + 9))

        if view.empty_message is not None:
            self._draw_fitted_text(
                view.empty_message,
                self.small_font,
                theme.TEXT_MUTED,
                rect.left + 12,
                rect.top + 34,
                rect.width - 24,
            )
            return

        inner_left = rect.left + 12
        inner_width = rect.width - 24
        gap = 10
        column_width = (inner_width - gap) // 2
        metric_top = rect.top + 34
        self._draw_metric(
            "Selected move",
            view.selected_move,
            inner_left,
            metric_top,
            column_width,
        )
        self._draw_metric(
            "Evaluation",
            view.evaluation,
            inner_left + column_width + gap,
            metric_top,
            column_width,
        )

        if rect.height < 92:
            return
        second_row = metric_top + 42
        self._draw_metric(
            "Depth",
            view.depth,
            inner_left,
            second_row,
            column_width,
        )
        self._draw_metric(
            "Elapsed",
            view.elapsed,
            inner_left + column_width + gap,
            second_row,
            column_width,
        )

        detail_y = second_row + 43
        if detail_y + 14 >= rect.bottom:
            return
        self._draw_fitted_text(
            view.metrics_detail,
            self.small_font,
            theme.TEXT_MUTED,
            inner_left,
            detail_y,
            inner_width,
        )

        pv_y = detail_y + 21
        if pv_y + 14 >= rect.bottom:
            return
        self._draw_fitted_text(
            f"Principal variation  {view.principal_variation}",
            self.small_font,
            theme.TEXT,
            inner_left,
            pv_y,
            inner_width,
        )

        candidate_y = pv_y + 25
        if candidate_y + 16 >= rect.bottom:
            return
        candidate_label = self.small_font.render("Top candidates", True, theme.ACCENT)
        self.screen.blit(candidate_label, (inner_left, candidate_y))
        candidate_y += 19
        for candidate in view.candidates:
            if candidate_y + 15 > rect.bottom - 4:
                break
            rank_text = self.small_font.render(
                f"{candidate.rank}.", True, theme.TEXT_FAINT
            )
            move_text = self.metric_font.render(candidate.move, True, theme.TEXT)
            score_text = self.metric_font.render(
                candidate.score, True, theme.TEXT_MUTED
            )
            self.screen.blit(rank_text, (inner_left, candidate_y + 1))
            self.screen.blit(move_text, (inner_left + 22, candidate_y))
            self.screen.blit(
                score_text,
                score_text.get_rect(topright=(rect.right - 12, candidate_y)),
            )
            candidate_y += 17

    def analysis_title(self) -> str:
        return self._analysis_view().title

    def _draw_metric(
        self,
        label: str,
        value: str,
        x: int,
        y: int,
        width: int,
    ) -> None:
        self._draw_fitted_text(label, self.small_font, theme.TEXT_MUTED, x, y, width)
        self._draw_fitted_text(value, self.metric_font, theme.TEXT, x, y + 15, width)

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
        return self._status_view(snapshot).detail

    def match_status(self, snapshot) -> tuple[str, tuple[int, int, int]]:
        view = self._status_view(snapshot)
        return view.title, self._tone_color(view.tone)

    def _decision_heatmap(self) -> dict[tuple[int, int], float]:
        return decision_heatmap(self.last_decision)

    def _status_view(self, snapshot):
        return derive_status_view(
            snapshot,
            mode=self.state.mode,
            is_human_turn=self.is_human_turn,
            is_ai_turn=self.is_ai_turn,
            pending=self.coordinator.pending,
            paused=self.paused,
            issue=self.issue,
            notice=self.notice,
            status_message=self.status_message,
        )

    def _analysis_view(self) -> AnalysisView:
        return derive_analysis_view(
            self.last_decision,
            pending=self.coordinator.pending,
            issue=self.issue,
        )

    @staticmethod
    def _tone_color(tone: StatusTone) -> tuple[int, int, int]:
        return {
            StatusTone.TEXT: theme.TEXT,
            StatusTone.ACCENT: theme.ACCENT,
            StatusTone.MUTED: theme.TEXT_MUTED,
            StatusTone.ERROR: theme.ERROR,
        }[tone]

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
        retryable_issue = self.issue is not None and self.issue.retryable
        self.control_panel.sync(
            ControlViewState(
                mode=self.state.mode,
                board_size=self.state.board.size,
                human_side=self.human_side,
                difficulty=self.difficulty,
                heatmap_enabled=self.heatmap_enabled,
                paused=self.paused,
                analytics_expanded=self.analytics_expanded,
                controls_visible=not self.controls_collapsed_for_analysis,
                has_moves=bool(self.state.board.moves),
                result=self.state.result,
                retryable_issue=retryable_issue,
            )
        )

    @staticmethod
    def _next_value(value, values):
        index = values.index(value)
        return values[(index + 1) % len(values)]

    @staticmethod
    def _coordinate(move: tuple[int, int] | None) -> str:
        return coordinate(move)

    @staticmethod
    def _format_evaluation(value: float) -> str:
        return format_evaluation(value)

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
        return last_move_text(snapshot)

    @staticmethod
    def _mode_label(mode: GameMode) -> str:
        return mode_label(mode)

    def run(self) -> None:
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                if not self.running:
                    break
                self.update()
                self.render()
                self.clock.tick(TARGET_FPS)
        finally:
            self.close()

    def close(self) -> None:
        self.running = False
        super().close()
        pygame.quit()
