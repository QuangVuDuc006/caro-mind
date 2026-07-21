import pytest

from ai.evaluator import WIN_SCORE
from ai.minimax_agent import MinimaxAgent
from game.game_state import GameResult, GameState


def _play(*moves: tuple[int, int]) -> GameState:
    state = GameState()
    for move in moves:
        state.make_move(*move)
    return state


def winning_state() -> GameState:
    return _play(
        (7, 4),
        (7, 3),
        (7, 5),
        (0, 0),
        (7, 6),
        (0, 2),
        (7, 7),
        (0, 4),
    )


def blocking_state() -> GameState:
    return _play(
        (7, 3),
        (7, 4),
        (0, 0),
        (7, 5),
        (0, 2),
        (7, 6),
        (0, 4),
        (7, 7),
    )


def comparison_state() -> GameState:
    return _play(
        (7, 7),
        (7, 8),
        (8, 8),
        (6, 6),
        (8, 7),
        (6, 7),
    )


def unavoidable_loss_state() -> GameState:
    return _play(
        (0, 0),
        (7, 5),
        (0, 2),
        (7, 6),
        (2, 0),
        (7, 7),
        (2, 2),
        (7, 8),
    )


def test_minimax_takes_win_and_blocks_loss():
    agent = MinimaxAgent(
        depth=2,
        use_alpha_beta=False,
        top_k=8,
        time_limit_seconds=None,
    )

    assert agent.choose_move(winning_state()).move == (7, 8)
    assert agent.choose_move(blocking_state()).move == (7, 8)


def test_alpha_beta_matches_plain_minimax():
    state = comparison_state()
    plain = MinimaxAgent(
        depth=3,
        use_alpha_beta=False,
        top_k=6,
        time_limit_seconds=None,
    )
    pruned = MinimaxAgent(
        depth=3,
        use_alpha_beta=True,
        top_k=6,
        time_limit_seconds=None,
    )

    plain_decision = plain.choose_move(state)
    pruned_decision = pruned.choose_move(state)

    assert pruned_decision.move == plain_decision.move
    assert pruned_decision.evaluation == plain_decision.evaluation
    assert pruned_decision.metrics.nodes <= plain_decision.metrics.nodes


def test_search_does_not_mutate_input_state():
    state = comparison_state()
    before = state.snapshot()

    MinimaxAgent(depth=2, top_k=6).choose_move(state)

    assert state.snapshot() == before


def test_terminal_scores_prefer_the_earliest_win_and_include_ply():
    decision = MinimaxAgent(depth=2, top_k=8).choose_move(winning_state())

    assert decision.move == (7, 8)
    assert decision.evaluation == WIN_SCORE - 1
    assert decision.principal_variation == ((7, 8),)


def test_forced_loss_score_includes_the_terminal_ply():
    decision = MinimaxAgent(depth=2, top_k=8).choose_move(
        unavoidable_loss_state()
    )

    assert decision.evaluation == -WIN_SCORE + 2


def test_terminal_state_returns_an_empty_decision():
    state = winning_state()
    state.make_move(7, 8)
    assert state.result is GameResult.X_WINS

    decision = MinimaxAgent(depth=2).choose_move(state)

    assert decision.move is None
    assert decision.candidates == ()
    assert decision.principal_variation == ()
    assert decision.metrics.nodes == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"depth": 0}, "depth"),
        ({"depth": True}, "depth"),
        ({"use_alpha_beta": 1}, "use_alpha_beta"),
        ({"radius": 0}, "radius"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": True}, "top_k"),
        ({"time_limit_seconds": 0}, "time_limit_seconds"),
        ({"time_limit_seconds": float("nan")}, "time_limit_seconds"),
        ({"time_limit_seconds": float("inf")}, "time_limit_seconds"),
        ({"time_limit_seconds": 10**400}, "time_limit_seconds"),
    ],
)
def test_constructor_rejects_invalid_search_limits(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MinimaxAgent(**kwargs)
