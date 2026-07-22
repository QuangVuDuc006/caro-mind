import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from game.constants import PLAYER_X
from game.game_state import GameMode, GameResult
from ui.app_layout import calculate_app_layout
from ui.control_panel import ControlAction, ControlPanel, ControlViewState


def _view_state(**overrides) -> ControlViewState:
    values = {
        "mode": GameMode.HUMAN_VS_AI,
        "board_size": 15,
        "human_side": PLAYER_X,
        "difficulty": "medium",
        "heatmap_enabled": True,
        "paused": False,
        "analytics_expanded": False,
        "controls_visible": True,
        "has_moves": True,
        "result": GameResult.IN_PROGRESS,
        "retryable_issue": False,
    }
    values.update(overrides)
    return ControlViewState(**values)


def test_control_panel_derives_labels_and_enabled_state():
    panel = ControlPanel()
    panel.sync(_view_state(retryable_issue=True))

    assert panel.mode_button.value == "Human vs AI"
    assert panel.size_button.value == "15 x 15"
    assert panel.side_button.value == "X (first)"
    assert panel.difficulty_button.value == "Medium"
    assert panel.heatmap_button.label == "Hide heatmap"
    assert panel.pause_button.label == "Retry AI"
    assert panel.pause_button.enabled
    assert panel.undo_button.enabled


def test_hidden_controls_leave_focus_traversal_and_cannot_activate():
    panel = ControlPanel()
    desktop = calculate_app_layout(
        1180,
        760,
        board_size=15,
        analytics_expanded=True,
    )
    panel.apply_layout(desktop)
    panel.sync(_view_state(analytics_expanded=True))
    old_mode_center = panel.mode_button.rect.center
    panel.focus(ControlAction.MODE)
    assert panel.focused_action is ControlAction.MODE

    narrow = calculate_app_layout(
        320,
        800,
        board_size=15,
        analytics_expanded=True,
    )
    panel.apply_layout(narrow)
    panel.sync(
        _view_state(
            analytics_expanded=True,
            controls_visible=False,
        )
    )

    assert not panel.mode_button.visible
    assert panel.focused_action is None
    assert panel.activate_focused() is None
    assert panel.action_at(old_mode_center) is None
    assert panel.visible_controls == (panel.analytics_button,)

    panel.move_focus(1)
    assert panel.focused_action is ControlAction.ANALYTICS


def test_focus_traversal_skips_disabled_visible_controls():
    panel = ControlPanel()
    panel.apply_layout(
        calculate_app_layout(
            1180,
            760,
            board_size=15,
            analytics_expanded=False,
        )
    )
    panel.sync(
        _view_state(
            mode=GameMode.HUMAN_VS_HUMAN,
            has_moves=False,
        )
    )

    panel.focus(ControlAction.SIZE)
    panel.move_focus(1)

    assert panel.focused_action is ControlAction.HEATMAP
