"""Responsive Pygame shell for local human play."""

from __future__ import annotations

import pygame

from config import DEFAULT_WINDOW_SIZE, MIN_WINDOW_SIZE, SUPPORTED_BOARD_SIZES, TARGET_FPS
from game.constants import PLAYER_X
from game.errors import GameError
from game.game_state import GameMode, GameResult, GameState

from . import theme
from .board_renderer import BoardRenderer
from .components import Button
from .layout import BoardGeometry


class PygameApp:
    """Own the desktop event loop while delegating all rules to ``GameState``."""

    def __init__(
        self,
        size: int = 15,
        mode: GameMode | str = GameMode.HUMAN_VS_HUMAN,
        seed: int | None = None,
    ) -> None:
        if size not in SUPPORTED_BOARD_SIZES:
            supported = ", ".join(str(value) for value in SUPPORTED_BOARD_SIZES)
            raise ValueError(f"size must be one of: {supported}")
        game_mode = GameMode(mode)
        if game_mode is not GameMode.HUMAN_VS_HUMAN:
            raise ValueError("Phase 2 supports only human_vs_human mode")

        pygame.init()
        pygame.display.set_caption("CaroMind AI")
        self.screen = pygame.display.set_mode(DEFAULT_WINDOW_SIZE, pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.state = GameState(size=size, mode=game_mode)
        self.seed = seed
        self.running = True
        self.status_message = ""
        self.hover_cell: tuple[int, int] | None = None
        self.renderer = BoardRenderer()

        self.title_font = pygame.font.SysFont(theme.FONT_NAME, 32, bold=True)
        self.heading_font = pygame.font.SysFont(theme.FONT_NAME, 19, bold=True)
        self.body_font = pygame.font.SysFont(theme.FONT_NAME, 16)
        self.small_font = pygame.font.SysFont(theme.FONT_NAME, 13)

        self.geometry = BoardGeometry(0, 0, 1, size)
        self.panel_rect = pygame.Rect(0, 0, 1, 1)
        self.restart_button = Button(pygame.Rect(0, 0, 1, 1), "Restart", accent=True)
        self.undo_button = Button(pygame.Rect(0, 0, 1, 1), "Undo")
        self._reflow(*self.screen.get_size())

    def _reflow(self, width: int, height: int) -> None:
        margin = max(18, min(32, round(min(width, height) * 0.04)))
        panel_width = max(250, min(330, round(width * 0.28)))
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
        button_gap = 10
        button_width = (self.panel_rect.width - 40 - button_gap) // 2
        button_top = self.panel_rect.bottom - 74
        self.undo_button.rect = pygame.Rect(
            self.panel_rect.left + 20,
            button_top,
            button_width,
            48,
        )
        self.restart_button.rect = pygame.Rect(
            self.undo_button.rect.right + button_gap,
            button_top,
            button_width,
            48,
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
            self.hover_cell = self.geometry.cell_at(*event.pos)
            return
        if event.type != pygame.MOUSEBUTTONUP or event.button != 1:
            return

        if self.restart_button.contains(event.pos):
            self.state.restart()
            self.undo_button.enabled = False
            self.status_message = "A fresh board is ready."
            self.hover_cell = None
            return
        if self.undo_button.contains(event.pos):
            try:
                self.state.undo_move()
                self.undo_button.enabled = bool(self.state.board.moves)
                self.status_message = "Last move removed."
            except GameError:
                self.status_message = "There is no move to undo yet."
            return

        cell = self.geometry.cell_at(*event.pos)
        if cell is None:
            return
        try:
            self.state.make_move(*cell)
            self.undo_button.enabled = True
            self.status_message = ""
        except GameError as error:
            self.status_message = str(error)

    def render(self) -> None:
        self.screen.fill(theme.BACKGROUND)
        snapshot = self.state.snapshot()
        self.renderer.draw(
            self.screen,
            snapshot,
            self.geometry,
            hover_cell=self.hover_cell,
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
        x = self.panel_rect.left + 22
        y = self.panel_rect.top + 24

        mark = pygame.Rect(x, y + 3, 10, 28)
        pygame.draw.rect(self.screen, theme.ACCENT, mark, border_radius=5)
        title = self.title_font.render("CaroMind", True, theme.TEXT)
        self.screen.blit(title, (x + 21, y))
        subtitle = self.small_font.render("LOCAL PLAY  /  AI LAB", True, theme.TEXT_MUTED)
        self.screen.blit(subtitle, (x, y + 44))

        status_rect = pygame.Rect(x, y + 82, self.panel_rect.width - 44, 104)
        pygame.draw.rect(self.screen, theme.SURFACE_RAISED, status_rect, border_radius=14)
        eyebrow = self.small_font.render("MATCH STATUS", True, theme.TEXT_MUTED)
        self.screen.blit(eyebrow, (status_rect.left + 16, status_rect.top + 14))
        status, status_color = self._status(snapshot)
        status_text = self.heading_font.render(status, True, status_color)
        self.screen.blit(status_text, (status_rect.left + 16, status_rect.top + 39))
        detail = self.status_message or self._last_move_text(snapshot)
        detail_text = self.small_font.render(detail, True, theme.TEXT_MUTED)
        self.screen.blit(detail_text, (status_rect.left + 16, status_rect.top + 72))

        info_top = status_rect.bottom + 28
        self._draw_info_row("MODE", self._mode_label(snapshot.mode), x, info_top)
        self._draw_info_row(
            "BOARD", f"{snapshot.size} × {snapshot.size}", x, info_top + 54
        )
        self._draw_info_row(
            "MOVES", f"{len(snapshot.moves):02d}", x, info_top + 108
        )

        rule_y = info_top + 174
        pygame.draw.line(
            self.screen,
            theme.BORDER,
            (x, rule_y),
            (self.panel_rect.right - 22, rule_y),
        )
        hint = self.small_font.render("Click any open cell to place a stone.", True, theme.TEXT_MUTED)
        self.screen.blit(hint, (x, rule_y + 18))

        mouse_position = pygame.mouse.get_pos()
        self.undo_button.enabled = bool(snapshot.moves)
        self.undo_button.draw(self.screen, self.body_font, mouse_position)
        self.restart_button.draw(self.screen, self.body_font, mouse_position)

    def _draw_info_row(self, label: str, value: str, x: int, y: int) -> None:
        label_surface = self.small_font.render(label, True, theme.TEXT_MUTED)
        value_surface = self.body_font.render(value, True, theme.TEXT)
        self.screen.blit(label_surface, (x, y))
        self.screen.blit(value_surface, (x, y + 19))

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
                self.render()
                self.clock.tick(TARGET_FPS)
        finally:
            self.close()

    def close(self) -> None:
        self.running = False
        pygame.quit()
