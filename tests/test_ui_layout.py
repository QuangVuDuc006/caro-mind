import pytest

from ui.layout import BoardGeometry


def test_board_geometry_round_trips_cells():
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)
    center = geometry.cell_center(7, 9)
    assert geometry.cell_at(*center) == (7, 9)


def test_board_geometry_rejects_panel_click():
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=20)
    assert geometry.cell_at(700, 300) is None


def test_board_geometry_uses_half_open_board_bounds():
    geometry = BoardGeometry(left=20, top=30, pixels=600, size=15)
    assert geometry.cell_at(20, 30) == (0, 0)
    assert geometry.cell_at(619, 629) == (14, 14)
    assert geometry.cell_at(620, 300) is None
    assert geometry.cell_at(300, 630) is None


def test_board_geometry_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="pixels must be positive"):
        BoardGeometry(left=0, top=0, pixels=0, size=15)
    with pytest.raises(ValueError, match="size must be positive"):
        BoardGeometry(left=0, top=0, pixels=600, size=0)
