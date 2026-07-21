import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from config import MIN_WINDOW_SIZE
from ai.models import AIDecision, CandidateScore, SearchMetrics
from game.constants import EMPTY, PLAYER_O, PLAYER_X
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
    args = parse_args(
        [
            "--size",
            "20",
            "--mode",
            "human_vs_ai",
            "--difficulty",
            "expert",
            "--side",
            "o",
            "--seed",
            "9",
        ]
    )
    assert args.size == 20
    assert args.mode is GameMode.HUMAN_VS_AI
    assert args.difficulty == "expert"
    assert args.human_side == "o"
    assert args.seed == 9


@pytest.mark.parametrize("mode", ["human_vs_ai", "ai_vs_ai"])
def test_cli_accepts_ai_modes_without_initializing_pygame(mode):
    pygame.quit()

    args = parse_args(["--mode", mode])

    assert args.mode is GameMode(mode)
    assert not pygame.get_init()
    assert not pygame.display.get_init()


@pytest.mark.parametrize("mode", [GameMode.HUMAN_VS_AI, GameMode.AI_VS_AI])
def test_app_renders_supported_ai_modes(mode):
    app = PygameApp(mode=mode, difficulty="easy")
    try:
        app.render()
        assert app.state.mode is mode
    finally:
        app.close()


def test_app_rejects_an_unknown_mode_before_initializing_pygame():
    pygame.quit()

    with pytest.raises(ValueError, match="is not a valid GameMode"):
        PygameApp(mode="network_play")

    assert not pygame.get_init()
    assert not pygame.display.get_init()


class _InstantAgent:
    def choose_move(self, state):
        move = next(
            (row, column)
            for row in range(state.board.size)
            for column in range(state.board.size)
            if state.board.cells[row][column] == EMPTY
        )
        return AIDecision(
            move=move,
            evaluation=12.0,
            candidates=(CandidateScore(move, 12.0), CandidateScore((0, 1), 1.0)),
            metrics=SearchMetrics(depth=1, nodes=4, prunes=1, table_hits=1),
            principal_variation=(move,),
            agent_name="instant",
        )


def test_human_vs_ai_dummy_loop_applies_one_background_move_and_draws_heatmap():
    app = PygameApp(
        mode=GameMode.HUMAN_VS_AI,
        difficulty="easy",
        agents={PLAYER_O: _InstantAgent()},
    )
    try:
        app.apply_human_move(7, 7)
        deadline = pygame.time.get_ticks() + 1000
        while app.state.board.occupied_count < 2 and pygame.time.get_ticks() < deadline:
            app.update()
            pygame.event.pump()

        assert app.state.board.occupied_count == 2
        assert app.last_decision is not None
        app.heatmap_enabled = True
        app.render()
        assert app.current_heatmap
    finally:
        app.close()


def test_setup_controls_cycle_mode_size_side_and_difficulty():
    app = PygameApp()
    try:
        app.render()
        for button in (
            app.mode_button,
            app.size_button,
            app.side_button,
            app.difficulty_button,
        ):
            app.handle_event(
                pygame.event.Event(
                    pygame.MOUSEBUTTONUP,
                    button=1,
                    pos=button.rect.center,
                )
            )

        assert app.state.mode is GameMode.HUMAN_VS_AI
        assert app.state.board.size == 20
        assert app.human_side == PLAYER_O
        assert app.difficulty == "hard"
        app.render()
    finally:
        app.close()


def test_ai_vs_ai_pause_control_prevents_background_scheduling():
    app = PygameApp(
        mode=GameMode.AI_VS_AI,
        difficulty="easy",
        agents={PLAYER_X: _InstantAgent(), PLAYER_O: _InstantAgent()},
    )
    try:
        app.toggle_pause()
        for _ in range(5):
            app.update()
        assert app.paused
        assert app.state.board.occupied_count == 0
        app.render()
    finally:
        app.close()


def test_board_mouse_click_is_ignored_while_ai_owns_the_turn():
    app = PygameApp(
        mode=GameMode.HUMAN_VS_AI,
        difficulty="easy",
        agents={PLAYER_O: _InstantAgent()},
    )
    try:
        first = app.geometry.cell_center(7, 7)
        second = app.geometry.cell_center(7, 8)
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=first))
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=second))

        assert app.state.board.occupied_count == 1
        assert app.state.current_player == PLAYER_O
    finally:
        app.close()


def test_analytics_text_includes_decision_candidates_pv_and_all_metrics():
    app = PygameApp(mode=GameMode.AI_VS_AI, difficulty="easy")
    try:
        app.apply_ai_decision(
            AIDecision(
                move=(7, 7),
                evaluation=12.5,
                candidates=(
                    CandidateScore((7, 7), 12.5),
                    CandidateScore((7, 0), 11.5),
                    CandidateScore((7, 1), 10.5),
                    CandidateScore((7, 2), 9.5),
                    CandidateScore((7, 3), 8.5),
                ),
                metrics=SearchMetrics(
                    depth=3,
                    nodes=40,
                    prunes=9,
                    table_hits=4,
                    elapsed_seconds=0.125,
                ),
                principal_variation=((7, 7), (7, 8)),
                agent_name="metrics-ai",
            )
        )

        text = "\n".join(app.analytics_lines())
        assert "Selected" in text
        assert "Eval" in text
        assert "Depth" in text
        assert "Nodes" in text
        assert "Prunes" in text
        assert "Table hits" in text
        assert "Elapsed" in text
        assert "PV" in text
        assert all(f"#{rank}" in text for rank in range(1, 6))
    finally:
        app.close()
