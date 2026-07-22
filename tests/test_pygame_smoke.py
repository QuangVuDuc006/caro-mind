import os
from threading import Event

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from config import MIN_NARROW_WINDOW_HEIGHT, MIN_WINDOW_SIZE
from ai.models import AIDecision, CandidateScore, SearchMetrics
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.game_state import GameMode, GameResult, GameSnapshot, GameState
from main import parse_args
from ui import theme
from ui.board_renderer import BoardRenderer
from ui.layout import BoardGeometry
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


def test_board_renderer_draws_cell_boundaries_not_center_intersections():
    state = GameState(size=15)
    surface = pygame.Surface((640, 640))
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)

    BoardRenderer().draw(surface, state.snapshot(), geometry)

    assert surface.get_at(geometry.cell_to_center(0, 0))[:3] == theme.BOARD
    assert surface.get_at((geometry.left, geometry.top + 100))[:3] == theme.GRID
    assert (
        surface.get_at((geometry.left + geometry.pixels, geometry.top + 100))[:3]
        == theme.GRID
    )


def test_board_renderer_winning_line_passes_through_piece_centers():
    state = GameState(size=15)
    for col in range(4):
        state.make_move(3, col)
        state.make_move(4, col)
    state.make_move(3, 4)
    surface = pygame.Surface((640, 640))
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)

    BoardRenderer().draw(surface, state.snapshot(), geometry)

    first = geometry.cell_to_center(3, 0)
    second = geometry.cell_to_center(3, 1)
    between = ((first[0] + second[0]) // 2, first[1])
    assert surface.get_at(between)[:3] == theme.ACCENT


def test_board_renderer_keeps_all_corner_pieces_inside_the_board():
    state = GameState(size=15)
    for position in ((0, 0), (0, 14), (14, 0), (14, 14)):
        state.make_move(*position)
    surface = pygame.Surface((640, 640))
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)

    BoardRenderer().draw(surface, state.snapshot(), geometry)

    expected_colors = (
        theme.X_STONE,
        theme.O_STONE,
        theme.X_STONE,
        theme.O_STONE,
    )
    for position, expected in zip(
        ((0, 0), (0, 14), (14, 0), (14, 14)),
        expected_colors,
        strict=True,
    ):
        center = geometry.cell_to_center(*position)
        assert surface.get_at(center)[:3] == expected
        rect = pygame.Rect(geometry.cell_to_rect(*position))
        assert rect.collidepoint(center)


def test_board_renderer_does_not_allocate_a_window_surface_per_stone(monkeypatch):
    cells = tuple(
        tuple(PLAYER_X if (row + column) % 2 == 0 else PLAYER_O for column in range(20))
        for row in range(20)
    )
    snapshot = GameSnapshot(
        size=20,
        cells=cells,
        current_player=PLAYER_X,
        result=GameResult.IN_PROGRESS,
        mode=GameMode.HUMAN_VS_HUMAN,
        moves=(),
        winning_cells=(),
    )
    surface = pygame.Surface((1180, 760))
    geometry = BoardGeometry(left=20, top=20, pixels=700, size=20)
    original_surface = pygame.Surface
    allocations = []

    def tracked_surface(size, *args, **kwargs):
        allocations.append(tuple(size))
        return original_surface(size, *args, **kwargs)

    monkeypatch.setattr("ui.board_renderer.pygame.Surface", tracked_surface)

    BoardRenderer().draw(surface, snapshot, geometry)

    assert allocations.count(surface.get_size()) <= 1


def test_app_handles_board_click_undo_and_restart_with_mouse():
    app = PygameApp(size=15)
    try:
        app.render()
        center = app.geometry.cell_center(7, 7)
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=center))
        assert app.state.snapshot().cells[7][7] == PLAYER_X

        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=app.undo_button.rect.center,
            )
        )
        assert app.state.snapshot().cells[7][7] == EMPTY

        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=center))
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

        assert app.screen.get_size() == (
            MIN_WINDOW_SIZE[0],
            MIN_NARROW_WINDOW_HEIGHT,
        )
        board_rect = pygame.Rect(
            app.geometry.left,
            app.geometry.top,
            app.geometry.pixels,
            app.geometry.pixels,
        )
        assert app.screen.get_rect().contains(board_rect)
        assert app.screen.get_rect().contains(app.panel_rect)
        assert not board_rect.colliderect(app.panel_rect)
        assert board_rect.bottom < app.panel_rect.top
        for control in app.focusable_controls:
            assert app.panel_rect.contains(control.rect)
    finally:
        app.close()


def test_narrow_layout_keeps_square_board_above_controls():
    app = PygameApp(size=15)
    try:
        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=(390, 844),
                w=390,
                h=844,
            )
        )

        board_rect = pygame.Rect(
            app.geometry.left,
            app.geometry.top,
            app.geometry.pixels,
            app.geometry.pixels,
        )
        assert board_rect.width == board_rect.height
        assert board_rect.bottom < app.panel_rect.top
        assert app.panel_rect.width <= app.screen.get_width() - 20
        assert all(control.rect.height >= 44 for control in app.focusable_controls)
        app.render()
    finally:
        app.close()


def test_analysis_is_collapsed_by_default_and_toggles_from_control():
    app = PygameApp()
    try:
        assert not app.analytics_expanded

        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=app.analytics_button.rect.center,
            )
        )

        assert app.analytics_expanded
        assert app.analytics_button.label == "Hide analysis"
        app.render()
    finally:
        app.close()


def test_narrow_analysis_disclosure_replaces_controls_with_full_details():
    app = PygameApp()
    try:
        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=(320, 800),
                w=320,
                h=800,
            )
        )
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=app.analytics_button.rect.center,
            )
        )

        assert app.analytics_expanded
        assert app.analytics_rect.height >= 250
        assert not app.mode_button.enabled
        assert app.analytics_button.enabled
        app.render()
    finally:
        app.close()


def test_escape_from_narrow_analysis_restores_setup_and_action_controls():
    app = PygameApp()
    try:
        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=(320, 800),
                w=320,
                h=800,
            )
        )
        app.handle_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=app.analytics_button.rect.center,
            )
        )

        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0))

        assert not app.analytics_expanded
        assert not app.controls_collapsed_for_analysis
        for control in app.focusable_controls:
            assert app.panel_rect.contains(control.rect)
    finally:
        app.close()


def test_keyboard_focus_and_activation_cycle_setup_controls():
    app = PygameApp()
    try:
        original_mode = app.state.mode
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert app.mode_button.focused

        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))

        assert app.state.mode is not original_mode
    finally:
        app.close()


def test_desktop_focused_control_cannot_activate_after_expanded_narrow_resize():
    app = PygameApp()
    try:
        app.analytics_expanded = True
        app._reflow(1180, 760)
        app._sync_control_labels()
        app._set_focus(0)
        original_mode = app.state.mode
        assert app.mode_button.focused

        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=(320, 800),
                w=320,
                h=800,
            )
        )
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))

        assert app.state.mode is original_mode
        assert not app.mode_button.focused
        assert app.focusable_controls == (app.analytics_button,)

        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
        assert app.analytics_button.focused
    finally:
        app.close()


def test_match_status_distinguishes_human_ai_and_paused_turns():
    human_app = PygameApp(
        mode=GameMode.HUMAN_VS_AI,
        difficulty="easy",
        agents={PLAYER_O: _InstantAgent()},
    )
    ai_app = PygameApp(
        mode=GameMode.AI_VS_AI,
        difficulty="easy",
        agents={PLAYER_X: _InstantAgent(), PLAYER_O: _InstantAgent()},
    )
    try:
        assert human_app.match_status(human_app.state.snapshot())[0] == "Your turn"
        human_app.apply_human_move(7, 7)
        human_app.schedule_ai_if_needed()
        assert human_app.match_status(human_app.state.snapshot())[0] == "AI is thinking"

        ai_app.toggle_pause()
        assert ai_app.match_status(ai_app.state.snapshot())[0] == "Paused"
    finally:
        human_app.close()
        ai_app.close()


def test_forced_win_evaluation_uses_a_readable_label():
    assert PygameApp._format_evaluation(999_999_999.0) == "Winning move"
    assert PygameApp._format_evaluation(-999_999_999.0) == "Forced loss"
    assert PygameApp._format_evaluation(12.5) == "+12.50"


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


def test_pointer_state_marks_only_empty_playable_cells_as_clickable():
    app = PygameApp(size=15)
    try:
        center = app.geometry.cell_to_center(7, 7)
        app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=center))
        assert app.pointer_is_playable

        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=center))
        app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=center))
        assert not app.pointer_is_playable
    finally:
        app.close()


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


class _BlockingAgent(_InstantAgent):
    def __init__(self) -> None:
        self.entered = Event()
        self.release = Event()

    def choose_move(self, state):
        self.entered.set()
        assert self.release.wait(1.0)
        return super().choose_move(state)


class _EntryAgent(_InstantAgent):
    def __init__(self) -> None:
        self.entered = Event()

    def choose_move(self, state):
        self.entered.set()
        return super().choose_move(state)


class _FailingAgent:
    def choose_move(self, state):
        raise RuntimeError("search failed")


class _FailingLogger:
    def append(self, record):
        raise RuntimeError("log failed")


def test_pending_ai_keeps_position_changing_controls_enabled():
    agent = _BlockingAgent()
    app = PygameApp(
        mode=GameMode.HUMAN_VS_AI,
        difficulty="easy",
        agents={PLAYER_O: agent},
    )
    try:
        app.apply_human_move(7, 7)
        assert app.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)

        app.render()

        assert app.mode_button.enabled
        assert app.size_button.enabled
        assert app.difficulty_button.enabled
        assert app.undo_button.enabled
    finally:
        agent.release.set()
        app.close()


def test_quit_event_does_not_start_an_idle_ai_worker():
    agent = _EntryAgent()
    app = PygameApp(
        mode=GameMode.AI_VS_AI,
        difficulty="easy",
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.QUIT))

        app.run()

        assert not agent.entered.is_set()
    finally:
        app.close()


def test_worker_issue_enables_retry_ai_control():
    app = PygameApp(
        mode=GameMode.HUMAN_VS_AI,
        agents={PLAYER_O: _FailingAgent()},
    )
    try:
        app.apply_human_move(7, 7)
        assert app.schedule_ai_if_needed()
        deadline = pygame.time.get_ticks() + 1000
        while not app.coordinator.has_result and pygame.time.get_ticks() < deadline:
            pygame.event.pump()
        assert not app.poll_ai_result()

        app.render()

        assert app.issue is not None
        assert app.issue.retryable
        assert app.pause_button.enabled
        assert app.pause_button.label == "Retry AI"
    finally:
        app.close()


def test_match_log_issue_does_not_offer_retry_ai_or_clear_on_toggle():
    app = PygameApp(
        mode=GameMode.HUMAN_VS_HUMAN,
        match_logger=_FailingLogger(),
    )
    try:
        for column in range(4):
            app.apply_human_move(3, column)
            app.apply_human_move(4, column)
        app.apply_human_move(3, 4)
        issue = app.issue

        app.render()

        assert issue is not None
        assert not issue.retryable
        assert app.match_status(app.state.snapshot())[0] == "Match log unavailable"
        assert app.analysis_title() == "Match log unavailable"
        assert not app.pause_button.enabled
        assert app.pause_button.label != "Retry AI"

        app.toggle_pause()

        assert app.issue == issue
    finally:
        app.close()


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
