import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from game.constants import EMPTY, PLAYER_X
from game.game_state import GameMode
from main import parse_args
from ui.pygame_app import PygameApp


def test_app_can_render_one_frame_and_close():
    app = PygameApp(size=15)
    try:
        app.render()
        assert pygame.display.get_surface() is not None
    finally:
        app.close()


def test_app_handles_board_click_undo_and_restart_with_mouse():
    app = PygameApp(size=15)
    try:
        app.render()
        center = app.geometry.cell_center(7, 7)
        app.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=center)
        )
        assert app.state.snapshot().cells[7][7] == PLAYER_X

        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=app.undo_button.rect.center,
            )
        )
        assert app.state.snapshot().cells[7][7] == EMPTY

        app.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=center)
        )
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=app.restart_button.rect.center,
            )
        )
        snapshot = app.state.snapshot()
        assert not snapshot.moves
        assert snapshot.current_player == PLAYER_X
    finally:
        app.close()


def test_app_recalculates_board_geometry_on_resize():
    app = PygameApp(size=20)
    try:
        original = app.geometry
        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=(1000, 700),
                w=1000,
                h=700,
            )
        )
        assert pygame.display.get_surface().get_size() == (1000, 700)
        assert app.geometry != original
        assert app.geometry.cell_at(*app.geometry.cell_center(19, 19)) == (19, 19)
    finally:
        app.close()


def test_cli_parses_size_mode_and_seed():
    args = parse_args(["--size", "20", "--mode", "human_vs_human", "--seed", "9"])
    assert args.size == 20
    assert args.mode is GameMode.HUMAN_VS_HUMAN
    assert args.seed == 9
