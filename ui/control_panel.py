"""Pygame control ownership, focus navigation, and action hit testing."""

from dataclasses import dataclass
from enum import Enum

import pygame

from game.constants import PLAYER_X
from game.game_state import GameMode, GameResult

from .app_layout import AppLayout
from .components import Button, Selector
from .presentation import mode_label

Control = Button | Selector


class ControlAction(str, Enum):
    MODE = "mode"
    SIZE = "size"
    SIDE = "side"
    DIFFICULTY = "difficulty"
    HEATMAP = "heatmap"
    PAUSE = "pause"
    UNDO = "undo"
    RESTART = "restart"
    ANALYTICS = "analytics"


@dataclass(frozen=True, slots=True)
class ControlViewState:
    """Immutable inputs used to derive control labels and enabled states."""

    mode: GameMode
    board_size: int
    human_side: int
    difficulty: str
    heatmap_enabled: bool
    paused: bool
    analytics_expanded: bool
    controls_visible: bool
    has_moves: bool
    result: GameResult
    retryable_issue: bool


class ControlPanel:
    """Own concrete controls while exposing semantic actions to the app."""

    def __init__(self) -> None:
        placeholder = pygame.Rect(0, 0, 1, 1)
        self.mode_button = Selector(placeholder.copy(), "Mode", "")
        self.size_button = Selector(placeholder.copy(), "Board", "")
        self.side_button = Selector(placeholder.copy(), "Human", "")
        self.difficulty_button = Selector(placeholder.copy(), "AI level", "")
        self.heatmap_button = Button(placeholder.copy(), "Heatmap on")
        self.pause_button = Button(placeholder.copy(), "Pause AI")
        self.undo_button = Button(placeholder.copy(), "Undo")
        self.restart_button = Button(placeholder.copy(), "Restart", accent=True)
        self.analytics_button = Button(
            placeholder.copy(),
            "Show analysis",
            quiet=True,
        )
        self._items: tuple[tuple[ControlAction, Control], ...] = (
            (ControlAction.MODE, self.mode_button),
            (ControlAction.SIZE, self.size_button),
            (ControlAction.SIDE, self.side_button),
            (ControlAction.DIFFICULTY, self.difficulty_button),
            (ControlAction.HEATMAP, self.heatmap_button),
            (ControlAction.PAUSE, self.pause_button),
            (ControlAction.UNDO, self.undo_button),
            (ControlAction.RESTART, self.restart_button),
            (ControlAction.ANALYTICS, self.analytics_button),
        )
        self._focus_index = -1

    @property
    def all_controls(self) -> tuple[Control, ...]:
        return tuple(control for _, control in self._items)

    @property
    def visible_controls(self) -> tuple[Control, ...]:
        return tuple(control for _, control in self._items if control.visible)

    @property
    def focused_action(self) -> ControlAction | None:
        if self._focus_index < 0:
            return None
        action, control = self._items[self._focus_index]
        if not control.visible or not control.enabled or not control.focused:
            return None
        return action

    def apply_layout(self, layout: AppLayout) -> None:
        rects = dict(layout.control_rects)
        for action, control in self._items:
            rect = rects[action.value]
            control.visible = rect is not None
            if rect is not None:
                control.rect = pygame.Rect(rect)
        self._clear_invalid_focus()

    def sync(self, state: ControlViewState) -> None:
        self.mode_button.value = mode_label(state.mode)
        self.size_button.value = f"{state.board_size} x {state.board_size}"
        self.side_button.value = "X (first)" if state.human_side == PLAYER_X else "O"
        self.difficulty_button.value = state.difficulty.title()

        setup_enabled = state.controls_visible
        self.mode_button.enabled = setup_enabled
        self.size_button.enabled = setup_enabled
        self.side_button.enabled = setup_enabled and state.mode is GameMode.HUMAN_VS_AI
        self.difficulty_button.enabled = (
            setup_enabled and state.mode is not GameMode.HUMAN_VS_HUMAN
        )
        self.heatmap_button.label = (
            "Hide heatmap" if state.heatmap_enabled else "Show heatmap"
        )
        self.heatmap_button.enabled = state.controls_visible
        self.pause_button.enabled = state.controls_visible and (
            state.mode is GameMode.AI_VS_AI or state.retryable_issue
        )
        if state.retryable_issue:
            self.pause_button.label = "Retry AI"
        else:
            self.pause_button.label = "Resume AI" if state.paused else "Pause AI"
        self.undo_button.enabled = (
            state.has_moves
            and state.result is GameResult.IN_PROGRESS
            and state.controls_visible
        )
        self.restart_button.enabled = state.controls_visible
        self.restart_button.label = (
            "Play again" if state.result is not GameResult.IN_PROGRESS else "Restart"
        )
        self.analytics_button.enabled = True
        self.analytics_button.label = (
            "Hide analysis" if state.analytics_expanded else "Show analysis"
        )
        self._clear_invalid_focus()

    def focus(self, action: ControlAction) -> None:
        for index, (candidate, control) in enumerate(self._items):
            if candidate is action:
                if control.visible and control.enabled:
                    self._set_focus_index(index)
                else:
                    self.clear_focus()
                return
        raise ValueError(f"unknown control action: {action}")

    def focus_control(self, control: Control) -> None:
        for action, candidate in self._items:
            if candidate is control:
                self.focus(action)
                return
        raise ValueError("control is not owned by this panel")

    def move_focus(self, step: int) -> None:
        index = self._focus_index
        for _ in self._items:
            index = (index + step) % len(self._items)
            control = self._items[index][1]
            if control.visible and control.enabled:
                self._set_focus_index(index)
                return
        self.clear_focus()

    def action_at(self, position: tuple[int, int]) -> ControlAction | None:
        for action, control in self._items:
            if control.contains(position):
                return action
        return None

    def control_for(self, action: ControlAction) -> Control:
        for candidate, control in self._items:
            if candidate is action:
                return control
        raise ValueError(f"unknown control action: {action}")

    def activate_focused(self) -> ControlAction | None:
        return self.focused_action

    def clear_focus(self) -> None:
        self._focus_index = -1
        for _, control in self._items:
            control.focused = False

    def _set_focus_index(self, index: int) -> None:
        self._focus_index = index
        for control_index, (_, control) in enumerate(self._items):
            control.focused = control_index == index

    def _clear_invalid_focus(self) -> None:
        if self._focus_index < 0:
            return
        control = self._items[self._focus_index][1]
        if not control.visible or not control.enabled:
            self.clear_focus()


__all__ = ["ControlAction", "ControlPanel", "ControlViewState"]
