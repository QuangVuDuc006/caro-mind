import pytest

from ui.layout import BoardGeometry


def test_board_geometry_round_trips_cells():
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)
    center = geometry.cell_center(7, 9)
    assert geometry.cell_at(*center) == (7, 9)


def test_board_geometry_centers_all_four_corner_cells_inside_board():
    geometry = BoardGeometry(left=20, top=30, pixels=600, size=15)

    assert geometry.cell_to_center(0, 0) == (40, 50)
    assert geometry.cell_to_center(0, 14) == (600, 50)
    assert geometry.cell_to_center(14, 0) == (40, 610)
    assert geometry.cell_to_center(14, 14) == (600, 610)


def test_board_geometry_cell_rect_and_center_share_the_same_coordinates():
    geometry = BoardGeometry(left=20, top=30, pixels=600, size=15)

    left, top, width, height = geometry.cell_to_rect(7, 9)
    center = geometry.cell_to_center(7, 9)

    assert (left, top, width, height) == (380, 310, 40, 40)
    assert center == (left + width // 2, top + height // 2)


def test_board_geometry_draws_size_plus_one_cell_boundaries():
    geometry = BoardGeometry(left=20, top=30, pixels=600, size=15)

    vertical, horizontal = geometry.grid_lines()

    assert len(vertical) == 16
    assert len(horizontal) == 16
    assert vertical[0] == ((20, 30), (20, 630))
    assert vertical[-1] == ((620, 30), (620, 630))
    assert horizontal[0] == ((20, 30), (620, 30))
    assert horizontal[-1] == ((20, 630), (620, 630))


def test_board_geometry_mapping_is_invariant_after_resize():
    small = BoardGeometry(left=12, top=18, pixels=300, size=15)
    large = BoardGeometry(left=24, top=36, pixels=750, size=15)

    assert small.point_to_cell(*small.cell_to_center(14, 14)) == (14, 14)
    assert large.point_to_cell(*large.cell_to_center(14, 14)) == (14, 14)
    assert small.is_cell_inside_board(0, 0)
    assert large.is_cell_inside_board(14, 14)
    assert not large.is_cell_inside_board(15, 14)


def test_non_divisible_pixel_size_keeps_every_center_inside_its_cell():
    geometry = BoardGeometry(left=17, top=23, pixels=613, size=20)

    for row in range(geometry.size):
        for column in range(geometry.size):
            center = geometry.cell_to_center(row, column)
            left, top, width, height = geometry.cell_to_rect(row, column)
            assert left <= center[0] < left + width
            assert top <= center[1] < top + height
            assert geometry.point_to_cell(*center) == (row, column)


def test_non_divisible_pixel_size_hit_testing_matches_rendered_rectangles():
    geometry = BoardGeometry(left=18, top=18, pixels=284, size=20)

    for row in range(geometry.size):
        for column in range(geometry.size):
            left, top, width, height = geometry.cell_to_rect(row, column)
            for point in (
                (left, top),
                (left + width - 1, top),
                (left, top + height - 1),
                (left + width - 1, top + height - 1),
            ):
                assert geometry.point_to_cell(*point) == (row, column)


def test_board_geometry_rejects_panel_click():
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=20)
    assert geometry.cell_at(700, 300) is None


def test_board_geometry_uses_half_open_board_bounds():
    geometry = BoardGeometry(left=20, top=30, pixels=600, size=15)
    assert geometry.point_to_cell(20, 30) == (0, 0)
    assert geometry.point_to_cell(619, 629) == (14, 14)
    assert geometry.point_to_cell(620, 300) is None
    assert geometry.point_to_cell(300, 630) is None


def test_board_geometry_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="pixels must be positive"):
        BoardGeometry(left=0, top=0, pixels=0, size=15)
    with pytest.raises(ValueError, match="size must be positive"):
        BoardGeometry(left=0, top=0, pixels=600, size=0)
