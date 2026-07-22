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

    def __init__(self) -> None:
        self._scratch: pygame.Surface | None = None

    def draw(
        self,
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
        *,
        hover_cell: Position | None = None,
        heatmap: Mapping[Position, float] | None = None,
        preview_player: int | None = None,
        move_progress: float = 1.0,
    ) -> None:
        board_rect = pygame.Rect(
            geometry.left,
            geometry.top,
            geometry.pixels,
            geometry.pixels,
        )
        frame_rect = board_rect.inflate(14, 14)
        pygame.draw.rect(
            surface,
            theme.BOARD_SHADOW,
            frame_rect.move(0, 7),
            border_radius=18,
        )
        pygame.draw.rect(
            surface,
            theme.BOARD_EDGE,
            frame_rect,
            border_radius=18,
        )
        pygame.draw.rect(surface, theme.BOARD, board_rect, border_radius=2)

        if heatmap:
            self._draw_heatmap(surface, geometry, heatmap)
        self._draw_cell_states(surface, snapshot, geometry)
        self._draw_grid(surface, geometry)
        self._draw_winning_line(surface, snapshot, geometry)
        if hover_cell is not None:
            self._draw_hover(
                surface,
                snapshot,
                geometry,
                hover_cell,
                preview_player,
            )
        self._draw_stones(surface, snapshot, geometry, move_progress)

    def _draw_heatmap(
        self,
        surface: pygame.Surface,
        geometry: BoardGeometry,
        heatmap: Mapping[Position, float],
    ) -> None:
        overlay = self._prepare_scratch(geometry)
        for (row, col), intensity in heatmap.items():
            if 0 <= row < geometry.size and 0 <= col < geometry.size:
                pygame.draw.rect(
                    overlay,
                    heat_color(intensity),
                    self._local_cell_rect(geometry, row, col),
                )
        surface.blit(overlay, (geometry.left, geometry.top))

    def _draw_cell_states(
        self,
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
    ) -> None:
        if not snapshot.winning_cells and not snapshot.moves:
            return
        overlay = self._prepare_scratch(geometry)
        winning = set(snapshot.winning_cells)
        for row, col in winning:
            pygame.draw.rect(
                overlay,
                (*theme.ACCENT, 54),
                self._local_cell_rect(geometry, row, col),
            )

        if snapshot.moves:
            row, col = snapshot.moves[-1].position
            rect = self._local_cell_rect(geometry, row, col)
            pygame.draw.rect(overlay, (*theme.ACCENT, 34), rect)
            pygame.draw.rect(
                overlay,
                (*theme.ACCENT, 220),
                rect.inflate(-4, -4),
                width=max(2, round(geometry.cell_size * 0.06)),
                border_radius=max(2, round(geometry.cell_size * 0.12)),
            )
        surface.blit(overlay, (geometry.left, geometry.top))

    @staticmethod
    def _draw_grid(surface: pygame.Surface, geometry: BoardGeometry) -> None:
        width = 2 if geometry.cell_size >= 34 else 1
        vertical, horizontal = geometry.grid_lines()
        for start, end in (*vertical, *horizontal):
            pygame.draw.line(surface, theme.GRID, start, end, width)

    @staticmethod
    def _draw_winning_line(
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
    ) -> None:
        if len(snapshot.winning_cells) < 2:
            return
        start = geometry.cell_to_center(*snapshot.winning_cells[0])
        end = geometry.cell_to_center(*snapshot.winning_cells[-1])
        pygame.draw.line(
            surface,
            theme.ACCENT,
            start,
            end,
            max(3, round(geometry.cell_size * 0.11)),
        )

    def _draw_hover(
        self,
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
        cell: Position,
        preview_player: int | None,
    ) -> None:
        row, col = cell
        if (
            not geometry.is_cell_inside_board(row, col)
            or snapshot.cells[row][col] != EMPTY
        ):
            return
        rect = self._local_cell_rect(geometry, row, col).inflate(-4, -4)
        hover = self._prepare_scratch(geometry)
        pygame.draw.rect(
            hover,
            (*theme.TEXT, 22),
            rect,
            border_radius=max(2, round(geometry.cell_size * 0.12)),
        )
        pygame.draw.rect(
            hover,
            (*theme.TEXT, 76),
            rect,
            width=1,
            border_radius=max(2, round(geometry.cell_size * 0.12)),
        )
        surface.blit(hover, (geometry.left, geometry.top))
        if preview_player is not None:
            BoardRenderer._draw_piece(
                surface,
                preview_player,
                geometry.cell_to_center(row, col),
                max(6, round(geometry.cell_size * 0.27)),
                alpha=92,
            )

    def _prepare_scratch(self, geometry: BoardGeometry) -> pygame.Surface:
        size = (geometry.pixels, geometry.pixels)
        if self._scratch is None or self._scratch.get_size() != size:
            self._scratch = pygame.Surface(size, pygame.SRCALPHA)
        else:
            self._scratch.fill((0, 0, 0, 0))
        return self._scratch

    @staticmethod
    def _local_cell_rect(
        geometry: BoardGeometry,
        row: int,
        col: int,
    ) -> pygame.Rect:
        rect = pygame.Rect(geometry.cell_to_rect(row, col))
        return rect.move(-geometry.left, -geometry.top)

    @staticmethod
    def _draw_stones(
        surface: pygame.Surface,
        snapshot: GameSnapshot,
        geometry: BoardGeometry,
        move_progress: float,
    ) -> None:
        radius = max(7, round(geometry.cell_size * 0.31))
        last_position = snapshot.moves[-1].position if snapshot.moves else None

        for row, cells in enumerate(snapshot.cells):
            for col, player in enumerate(cells):
                if player == EMPTY:
                    continue
                scale = move_progress if (row, col) == last_position else 1.0
                BoardRenderer._draw_piece(
                    surface,
                    player,
                    geometry.cell_to_center(row, col),
                    max(2, round(radius * max(0.0, min(1.0, scale)))),
                )

    @staticmethod
    def _draw_piece(
        surface: pygame.Surface,
        player: int,
        center: tuple[int, int],
        radius: int,
        *,
        alpha: int = 255,
    ) -> None:
        line_width = max(2, round(radius * 0.30))
        if alpha == 255:
            layer = surface
            draw_center = center
            x_color = theme.X_STONE
            o_outline = theme.O_OUTLINE
            o_color = theme.O_STONE
            destination = None
        else:
            padding = line_width + 2
            diameter = 2 * (radius + padding) + 1
            layer = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
            draw_center = (diameter // 2, diameter // 2)
            x_color = (*theme.X_STONE, alpha)
            o_outline = (*theme.O_OUTLINE, alpha)
            o_color = (*theme.O_STONE, alpha)
            destination = (
                center[0] - draw_center[0],
                center[1] - draw_center[1],
            )
        if player == PLAYER_X:
            offset = round(radius * 0.70)
            pygame.draw.line(
                layer,
                x_color,
                (draw_center[0] - offset, draw_center[1] - offset),
                (draw_center[0] + offset, draw_center[1] + offset),
                line_width,
            )
            pygame.draw.line(
                layer,
                x_color,
                (draw_center[0] + offset, draw_center[1] - offset),
                (draw_center[0] - offset, draw_center[1] + offset),
                line_width,
            )
        else:
            pygame.draw.circle(layer, o_outline, draw_center, radius)
            pygame.draw.circle(
                layer,
                o_color,
                draw_center,
                max(2, radius - line_width),
            )
        if destination is not None:
            surface.blit(layer, destination)
