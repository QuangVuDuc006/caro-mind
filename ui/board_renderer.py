"""Rendering for immutable game snapshots."""

from collections.abc import Mapping

import pygame

from game.constants import EMPTY, PLAYER_X
from game.game_state import GameSnapshot

from . import theme
from .heatmap import heat_color
from .layout import BoardGeometry

Position = tuple[int, int]


class BoardRenderer:
    """Draw a board snapshot without owning or mutating game state."""

    def draw(
        self,
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
        *,
        hover_cell: Position | None = None,
        heatmap: Mapping[Position, float] | None = None,
    ) -> None:
        board_rect = pygame.Rect(
            geometry.left,
            geometry.top,
            geometry.pixels,
            geometry.pixels,
        )
        pygame.draw.rect(surface, theme.BOARD_EDGE, board_rect, border_radius=14)
        inner = board_rect.inflate(-4, -4)
        pygame.draw.rect(surface, theme.BOARD, inner, border_radius=12)

        if heatmap:
            self._draw_heatmap(surface, geometry, heatmap)
        self._draw_grid(surface, geometry)
        if hover_cell is not None:
            self._draw_hover(surface, snapshot, geometry, hover_cell)
        self._draw_stones(surface, snapshot, geometry)

    @staticmethod
    def _cell_rect(geometry: BoardGeometry, row: int, col: int) -> pygame.Rect:
        left = round(geometry.left + col * geometry.cell_size)
        top = round(geometry.top + row * geometry.cell_size)
        right = round(geometry.left + (col + 1) * geometry.cell_size)
        bottom = round(geometry.top + (row + 1) * geometry.cell_size)
        return pygame.Rect(left, top, right - left, bottom - top)

    def _draw_heatmap(
        self,
        surface: pygame.Surface,
        geometry: BoardGeometry,
        heatmap: Mapping[Position, float],
    ) -> None:
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        for (row, col), intensity in heatmap.items():
            if 0 <= row < geometry.size and 0 <= col < geometry.size:
                pygame.draw.rect(
                    overlay,
                    heat_color(intensity),
                    self._cell_rect(geometry, row, col),
                )
        surface.blit(overlay, (0, 0))

    @staticmethod
    def _draw_grid(surface: pygame.Surface, geometry: BoardGeometry) -> None:
        inset = geometry.cell_size / 2
        start_x = round(geometry.left + inset)
        end_x = round(geometry.left + geometry.pixels - inset)
        start_y = round(geometry.top + inset)
        end_y = round(geometry.top + geometry.pixels - inset)
        width = 2 if geometry.cell_size >= 34 else 1

        for index in range(geometry.size):
            x, y = geometry.cell_center(index, index)
            pygame.draw.line(surface, theme.GRID, (start_x, y), (end_x, y), width)
            pygame.draw.line(surface, theme.GRID, (x, start_y), (x, end_y), width)

    def _draw_hover(
        self,
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
        cell: Position,
    ) -> None:
        row, col = cell
        if snapshot.cells[row][col] != EMPTY:
            return
        rect = self._cell_rect(geometry, row, col).inflate(-6, -6)
        hover = pygame.Surface(rect.size, pygame.SRCALPHA)
        hover.fill((*theme.TEXT, 24))
        surface.blit(hover, rect)

    @staticmethod
    def _draw_stones(
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
    ) -> None:
        radius = max(7, round(geometry.cell_size * 0.31))
        line_width = max(3, round(radius * 0.30))
        last_position = snapshot.moves[-1].position if snapshot.moves else None

        for row, cells in enumerate(snapshot.cells):
            for col, player in enumerate(cells):
                if player == EMPTY:
                    continue
                center = geometry.cell_center(row, col)
                if player == PLAYER_X:
                    offset = round(radius * 0.70)
                    pygame.draw.line(
                        surface,
                        theme.X_STONE,
                        (center[0] - offset, center[1] - offset),
                        (center[0] + offset, center[1] + offset),
                        line_width,
                    )
                    pygame.draw.line(
                        surface,
                        theme.X_STONE,
                        (center[0] + offset, center[1] - offset),
                        (center[0] - offset, center[1] + offset),
                        line_width,
                    )
                else:
                    pygame.draw.circle(surface, theme.O_OUTLINE, center, radius)
                    pygame.draw.circle(
                        surface,
                        theme.O_STONE,
                        center,
                        max(2, radius - line_width),
                    )
                if (row, col) == last_position:
                    pygame.draw.circle(
                        surface,
                        theme.LAST_MOVE,
                        center,
                        radius + 4,
                        width=2,
                    )
