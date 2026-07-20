import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from config import MIN_WINDOW_SIZE
from game.constants import EMPTY, PLAYER_X
from game.game_state import GameMode, GameState
from main import parse_args
from ui.pygame_app import PygameApp


def test_app_can_render_one_frame_and_close():
    app = PygameApp(size=15)
    try:
        app.render()
        assert pygame.display.get_surface() is not None
    finally:
        app.close()
    assert not pygame.get_init()
    assert not pygame.display.get_init()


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
        app.hover_cell = (7, 7)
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
        assert app.hover_cell is None
    finally:
        app.close()


def test_minimum_resized_layout_renders_with_separate_board_and_panel():
    app = PygameApp(size=20)
    try:
        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=(320, 240),
                w=320,
                h=240,
            )
        )
        app.render()

        assert app.screen.get_size() == MIN_WINDOW_SIZE
        board_rect = pygame.Rect(
            app.geometry.left,
            app.geometry.top,
            app.geometry.pixels,
            app.geometry.pixels,
        )
        assert app.screen.get_rect().contains(board_rect)
        assert app.screen.get_rect().contains(app.panel_rect)
        assert board_rect.right < app.panel_rect.left
        assert not board_rect.colliderect(app.panel_rect)
    finally:
        app.close()


def test_status_and_last_move_text_follow_the_snapshot():
    state = GameState(size=15)
    snapshot = state.snapshot()
    assert PygameApp._status(snapshot)[0] == "X to move"
    assert PygameApp._last_move_text(snapshot) == "X opens the game."

    state.make_move(2, 3)
    snapshot = state.snapshot()
    assert PygameApp._status(snapshot)[0] == "O to move"
    assert PygameApp._last_move_text(snapshot) == "Last move · row 3, column 4"

    state = GameState(size=15)
    for col in range(4):
        state.make_move(3, col)
        state.make_move(4, col)
    state.make_move(3, 4)
    assert PygameApp._status(state.snapshot())[0] == "X wins"


def test_cli_parses_size_mode_and_seed():
    args = parse_args(["--size", "20", "--mode", "human_vs_human", "--seed", "9"])
    assert args.size == 20
    assert args.mode is GameMode.HUMAN_VS_HUMAN
    assert args.seed == 9


@pytest.mark.parametrize("mode", ["human_vs_ai", "ai_vs_ai"])
def test_phase_two_cli_rejects_ai_modes_without_initializing_pygame(mode):
    pygame.quit()

    with pytest.raises(SystemExit) as error:
        parse_args(["--mode", mode])

    assert error.value.code == 2
    assert not pygame.get_init()
    assert not pygame.display.get_init()


@pytest.mark.parametrize("mode", [GameMode.HUMAN_VS_AI, GameMode.AI_VS_AI])
def test_phase_two_app_rejects_ai_modes_before_display_creation(mode):
    pygame.quit()

    with pytest.raises(ValueError, match="Phase 2 supports only human_vs_human"):
        PygameApp(mode=mode)

    assert not pygame.get_init()
    assert not pygame.display.get_init()


def test_app_rejects_an_unknown_mode_before_initializing_pygame():
    pygame.quit()

    with pytest.raises(ValueError, match="is not a valid GameMode"):
        PygameApp(mode="network_play")

    assert not pygame.get_init()
    assert not pygame.display.get_init()
