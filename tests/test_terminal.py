import pytest

from game.game_state import GameState
from game.terminal import main, parse_position, render_board


def test_parse_position_uses_one_based_input():
    assert parse_position("8 9", size=15) == (7, 8)


@pytest.mark.parametrize("value", ["", "1", "one two", "0 1", "6 1"])
def test_parse_position_rejects_invalid_coordinates(value):
    with pytest.raises(ValueError):
        parse_position(value, size=5)


def test_render_board_contains_stones():
    state = GameState(size=5)
    state.make_move(2, 2)
    rendered = render_board(state.snapshot())
    assert "X" in rendered
    assert "1 2 3 4 5" in rendered


def test_main_renders_a_board_then_accepts_quit(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _prompt: "quit")
    main(["--size", "5"])
    assert "1 2 3 4 5" in capsys.readouterr().out


@pytest.mark.parametrize("size", [15, 20])
def test_render_board_aligns_multidigit_headers_and_stones(size):
    state = GameState(size=size)
    state.make_move(0, 8)
    state.make_move(0, 9)
    state.make_move(0, 10)

    lines = render_board(state.snapshot()).splitlines()
    field_width = len(str(size))
    expected_header = " " * (field_width + 1) + " ".join(
        f"{column:>{field_width}}" for column in range(1, size + 1)
    )

    assert lines[0] == expected_header
    assert len(lines) == size + 1
    assert all(len(line) == len(expected_header) for line in lines)
    assert lines[1].split()[9:12] == ["X", "O", "X"]


def test_main_rejects_board_sizes_below_five_with_argparse_error(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--size", "4"])

    assert error.value.code == 2
    assert "--size must be at least 5" in capsys.readouterr().err
