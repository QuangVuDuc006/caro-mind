"""Pure responsive layout calculation for the desktop application."""

from dataclasses import dataclass

from .layout import BoardGeometry

RectTuple = tuple[int, int, int, int]
ControlRect = tuple[str, RectTuple | None]

CONTROL_NAMES = (
    "mode",
    "size",
    "side",
    "difficulty",
    "heatmap",
    "pause",
    "undo",
    "restart",
    "analytics",
)


@dataclass(frozen=True, slots=True)
class AppLayout:
    """Immutable board, panel, and control rectangles for one window size."""

    geometry: BoardGeometry
    panel_rect: RectTuple
    status_rect: RectTuple
    analytics_rect: RectTuple
    control_rects: tuple[ControlRect, ...]
    is_narrow: bool
    controls_collapsed: bool
    padding: int

    def control_rect(self, name: str) -> RectTuple | None:
        """Return the rectangle for a named control, or ``None`` when hidden."""

        for control_name, rect in self.control_rects:
            if control_name == name:
                return rect
        raise KeyError(name)


def calculate_app_layout(
    width: int,
    height: int,
    *,
    board_size: int,
    analytics_expanded: bool,
) -> AppLayout:
    """Calculate responsive geometry without importing or mutating Pygame state."""

    if width <= 0 or height <= 0:
        raise ValueError("window dimensions must be positive")

    is_narrow = width < 760 or width < height * 1.05
    margin = max(10, min(28, round(min(width, height) * 0.032)))
    frame_inset = 8

    if is_narrow:
        board_pixels = max(
            180,
            min(
                width - 2 * (margin + frame_inset),
                round(height * 0.38),
            ),
        )
        board_left = (width - board_pixels) // 2
        board_top = margin + frame_inset
        panel_top = board_top + board_pixels + margin + frame_inset
        panel_rect = (
            margin,
            panel_top,
            width - 2 * margin,
            height - panel_top - margin,
        )
    else:
        panel_width = max(300, min(360, round(width * 0.29)))
        board_pixels = max(
            240,
            min(
                height - 2 * (margin + frame_inset),
                width - panel_width - 3 * margin - 2 * frame_inset,
            ),
        )
        board_left = margin + frame_inset
        board_top = (height - board_pixels) // 2
        panel_left = board_left + board_pixels + margin + frame_inset
        panel_height = min(
            height - 2 * margin,
            700 if analytics_expanded else 490,
        )
        panel_top = (height - panel_height) // 2
        panel_rect = (
            panel_left,
            panel_top,
            width - panel_left - margin,
            panel_height,
        )

    geometry = BoardGeometry(
        left=board_left,
        top=board_top,
        pixels=board_pixels,
        size=board_size,
    )
    panel_left, panel_top, panel_width, panel_height = panel_rect
    padding = 14 if is_narrow else 18
    inner_left = panel_left + padding
    inner_width = panel_width - 2 * padding
    gap = 8
    column_width = (inner_width - gap) // 2

    status_top = panel_top + 54
    status_height = 66
    status_rect = (inner_left, status_top, inner_width, status_height)
    selector_top = status_top + status_height + 9
    controls_collapsed = is_narrow and analytics_expanded
    rects: dict[str, RectTuple | None] = {name: None for name in CONTROL_NAMES}

    if controls_collapsed:
        analysis_top = selector_top
    else:
        for index, name in enumerate(CONTROL_NAMES[:4]):
            row, column = divmod(index, 2)
            rects[name] = (
                inner_left + column * (column_width + gap),
                selector_top + row * 50,
                column_width,
                44,
            )

        control_top = selector_top + 2 * 50 + 6
        for index, name in enumerate(CONTROL_NAMES[4:8]):
            row, column = divmod(index, 2)
            rects[name] = (
                inner_left + column * (column_width + gap),
                control_top + row * 50,
                column_width,
                44,
            )
        analysis_top = control_top + 2 * 50 + 3

    rects["analytics"] = (inner_left, analysis_top, inner_width, 44)
    analytics_top = analysis_top + 44 + 7
    analytics_rect = (
        inner_left,
        analytics_top,
        inner_width,
        max(1, panel_top + panel_height - padding - analytics_top),
    )
    return AppLayout(
        geometry=geometry,
        panel_rect=panel_rect,
        status_rect=status_rect,
        analytics_rect=analytics_rect,
        control_rects=tuple((name, rects[name]) for name in CONTROL_NAMES),
        is_narrow=is_narrow,
        controls_collapsed=controls_collapsed,
        padding=padding,
    )


__all__ = [
    "AppLayout",
    "CONTROL_NAMES",
    "RectTuple",
    "calculate_app_layout",
]
