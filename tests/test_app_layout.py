from ui.app_layout import CONTROL_NAMES, calculate_app_layout


def _contains(outer, inner) -> bool:
    outer_left, outer_top, outer_width, outer_height = outer
    inner_left, inner_top, inner_width, inner_height = inner
    return (
        outer_left <= inner_left
        and outer_top <= inner_top
        and inner_left + inner_width <= outer_left + outer_width
        and inner_top + inner_height <= outer_top + outer_height
    )


def _overlaps(first, second) -> bool:
    first_left, first_top, first_width, first_height = first
    second_left, second_top, second_width, second_height = second
    return not (
        first_left + first_width <= second_left
        or second_left + second_width <= first_left
        or first_top + first_height <= second_top
        or second_top + second_height <= first_top
    )


def test_wide_layout_contains_board_panel_and_every_control():
    layout = calculate_app_layout(1180, 760, board_size=15, analytics_expanded=False)

    board_rect = (
        layout.geometry.left,
        layout.geometry.top,
        layout.geometry.pixels,
        layout.geometry.pixels,
    )
    assert not layout.is_narrow
    assert not layout.controls_collapsed
    assert not _overlaps(board_rect, layout.panel_rect)
    assert all(
        rect is not None and _contains(layout.panel_rect, rect)
        for _, rect in layout.control_rects
    )
    assert _contains(layout.panel_rect, layout.analytics_rect)


def test_narrow_layout_stacks_board_above_panel_with_full_controls():
    layout = calculate_app_layout(390, 844, board_size=20, analytics_expanded=False)

    board_bottom = layout.geometry.top + layout.geometry.pixels
    assert layout.is_narrow
    assert not layout.controls_collapsed
    assert board_bottom < layout.panel_rect[1]
    assert dict(layout.control_rects).keys() == set(CONTROL_NAMES)
    assert all(rect is not None for _, rect in layout.control_rects)


def test_expanded_narrow_layout_omits_hidden_controls_and_contains_analysis():
    layout = calculate_app_layout(320, 800, board_size=15, analytics_expanded=True)
    controls = dict(layout.control_rects)

    assert layout.controls_collapsed
    assert controls["analytics"] is not None
    assert all(controls[name] is None for name in CONTROL_NAMES if name != "analytics")
    assert layout.analytics_rect[3] >= 250
    assert _contains(layout.panel_rect, controls["analytics"])
    assert _contains(layout.panel_rect, layout.analytics_rect)


def test_expanded_desktop_layout_keeps_controls_visible():
    layout = calculate_app_layout(1180, 760, board_size=15, analytics_expanded=True)

    assert not layout.is_narrow
    assert not layout.controls_collapsed
    assert all(rect is not None for _, rect in layout.control_rects)
