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
