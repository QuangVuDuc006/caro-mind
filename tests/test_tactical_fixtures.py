from dataclasses import FrozenInstanceError, replace

import pytest

from analytics.benchmark import run_tactical_release_gates
from analytics.tactical_fixtures import tactical_fixtures
from config import EXPERT_SEARCH_MAX_DEPTH, HARD_SEARCH_DEPTH
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.game_state import GameResult
from game.rules import check_win_from


REQUIRED_TAGS = {
    "win_in_one",
    "block_win_in_one",
    "win_in_two",
    "open_four",
    "double_three",
    "double_threat",
    "forced_defense",
    "edge_board_tactic",
    "greedy_move_trap",
    "block_win_in_one_opposite",
    "fork_creation",
    "fork_prevention",
    "forced_loss_delay",
}


def test_tactical_fixture_corpus_is_versioned_immutable_and_complete():
    fixtures = tactical_fixtures()

    assert {fixture.scenario_tag for fixture in fixtures} == REQUIRED_TAGS
    assert len({fixture.name for fixture in fixtures}) == len(fixtures)
    assert len({fixture.seed for fixture in fixtures}) == len(fixtures)
    assert all(fixture.schema_version == 1 for fixture in fixtures)
    assert all(fixture.reason.strip() for fixture in fixtures)
    assert all(fixture.informational_time_limit_seconds > 0 for fixture in fixtures)
    assert {fixture.scenario_tag: fixture.medium_gate for fixture in fixtures} == {
        tag: tag != "win_in_two" for tag in REQUIRED_TAGS
    }
    with pytest.raises(FrozenInstanceError):
        fixtures[0].seed = 99


@pytest.mark.parametrize("fixture", tactical_fixtures(), ids=lambda item: item.name)
def test_fixture_replay_is_legal_nonterminal_and_has_expected_side(fixture):
    state = fixture.create_state()

    assert state.result is GameResult.IN_PROGRESS
    assert state.current_player == fixture.side_to_move
    assert len(state.board.moves) == len(fixture.moves)
    assert fixture.accepted_moves
    assert all(
        state.board.in_bounds(*move) and state.board.cells[move[0]][move[1]] == EMPTY
        for move in fixture.accepted_moves
    )


def test_fixture_serialization_is_deterministic_and_json_native():
    fixture = tactical_fixtures()[0]

    assert fixture.to_dict() == fixture.to_dict()
    assert fixture.to_dict()["schema_version"] == 1
    assert fixture.to_dict()["moves"] == [list(move) for move in fixture.moves]
    assert fixture.to_dict()["accepted_moves"] == [
        list(move) for move in sorted(fixture.accepted_moves)
    ]


@pytest.mark.parametrize(
    "fixture",
    [
        fixture
        for fixture in tactical_fixtures()
        if fixture.scenario_tag in {"win_in_one", "edge_board_tactic"}
    ],
    ids=lambda item: item.name,
)
def test_immediate_win_fixtures_accept_only_winning_moves(fixture):
    for move in fixture.accepted_moves:
        state = fixture.create_state()
        state.make_move(*move)
        assert state.result is GameResult.X_WINS


@pytest.mark.parametrize(
    "scenario_tag", ["block_win_in_one", "block_win_in_one_opposite"]
)
def test_block_fixture_accepted_move_prevents_the_immediate_loss(scenario_tag):
    fixture = next(
        item for item in tactical_fixtures() if item.scenario_tag == scenario_tag
    )
    state = fixture.create_state()
    assert _winning_moves_for(state, PLAYER_O) == fixture.accepted_moves
    state.make_move(*next(iter(fixture.accepted_moves)))
    assert _winning_moves_for(state, PLAYER_O) == set()


def _winning_moves_for(state, player):
    winning = set()
    for row in range(state.board.size):
        for column in range(state.board.size):
            if state.board.cells[row][column] != EMPTY:
                continue
            state.board.make_move(row, column, player)
            try:
                if check_win_from(state.board, row, column):
                    winning.add((row, column))
            finally:
                state.board.undo_move()
    return winning


def test_fork_creation_and_prevention_have_independent_structural_oracles():
    fixtures = {item.scenario_tag: item for item in tactical_fixtures()}
    creation = fixtures["fork_creation"]
    created = creation.create_state()
    created.make_move(*next(iter(creation.accepted_moves)))
    assert _winning_moves_for(created, PLAYER_X) == {
        (5, 2),
        (5, 7),
        (2, 2),
        (7, 7),
    }

    prevention = fixtures["fork_prevention"]
    threatened = prevention.create_state()
    center = next(iter(prevention.accepted_moves))
    threatened.board.make_move(*center, PLAYER_O)
    try:
        assert len(_winning_moves_for(threatened, PLAYER_O)) == 4
    finally:
        threatened.board.undo_move()
    threatened.make_move(*center)
    assert _winning_moves_for(threatened, PLAYER_O) == set()


def test_forced_loss_delay_blocks_now_but_cannot_prevent_the_later_fork():
    fixture = next(
        item for item in tactical_fixtures() if item.scenario_tag == "forced_loss_delay"
    )
    state = fixture.create_state()
    block = next(iter(fixture.accepted_moves))
    assert _winning_moves_for(state, PLAYER_O) == {block}

    for row in range(state.board.size):
        for column in range(state.board.size):
            if state.board.cells[row][column] != EMPTY or (row, column) == block:
                continue
            non_block = state.copy()
            non_block.make_move(row, column)
            non_block.make_move(*block)
            assert non_block.result is GameResult.O_WINS

    delayed = state.copy()
    delayed.make_move(*block)
    assert _winning_moves_for(delayed, PLAYER_O) == set()
    delayed.make_move(4, 4)
    for row in range(delayed.board.size):
        for column in range(delayed.board.size):
            if delayed.board.cells[row][column] != EMPTY:
                continue
            reply = delayed.copy()
            reply.make_move(row, column)
            assert _winning_moves_for(reply, PLAYER_O)


def test_open_four_move_retains_two_immediate_winning_ends():
    fixture = next(
        item for item in tactical_fixtures() if item.scenario_tag == "open_four"
    )
    for move in fixture.accepted_moves:
        state = fixture.create_state()
        state.make_move(*move)
        assert state.result is GameResult.IN_PROGRESS
        assert len(_winning_moves_for(state, PLAYER_X)) == 2


def test_double_three_and_double_threat_have_real_cross_axis_structure():
    fixtures = {item.scenario_tag: item for item in tactical_fixtures()}

    double_three = fixtures["double_three"].create_state()
    double_three.make_move(4, 4)
    assert [double_three.board.cells[4][column] for column in range(3, 6)] == [
        PLAYER_X
    ] * 3
    assert [double_three.board.cells[row][4] for row in range(3, 6)] == [PLAYER_X] * 3
    assert all(
        double_three.board.cells[row][column] == EMPTY
        for row, column in ((4, 2), (4, 6), (2, 4), (6, 4))
    )

    double_threat = fixtures["double_threat"].create_state()
    double_threat.make_move(4, 4)
    assert _winning_moves_for(double_threat, PLAYER_X) == {
        (4, 1),
        (4, 6),
        (1, 4),
        (6, 4),
    }


@pytest.mark.parametrize("scenario_tag", ["forced_defense", "greedy_move_trap"])
def test_defense_and_trap_moves_remove_every_immediate_opponent_win(scenario_tag):
    fixture = next(
        item for item in tactical_fixtures() if item.scenario_tag == scenario_tag
    )
    state = fixture.create_state()
    assert _winning_moves_for(state, -state.current_player) == fixture.accepted_moves

    state.make_move(*next(iter(fixture.accepted_moves)))
    assert _winning_moves_for(state, PLAYER_O) == set()


def test_win_in_two_move_creates_an_unavoidable_next_turn_win():
    fixture = next(
        item for item in tactical_fixtures() if item.scenario_tag == "win_in_two"
    )
    state = fixture.create_state()
    state.make_move(*next(iter(fixture.accepted_moves)))
    assert state.result is GameResult.IN_PROGRESS

    opponent_replies = [
        (row, column)
        for row in range(state.board.size)
        for column in range(state.board.size)
        if state.board.cells[row][column] == EMPTY
    ]
    for reply in opponent_replies:
        after_reply = state.copy()
        after_reply.make_move(*reply)
        assert after_reply.result is not GameResult.O_WINS, (
            f"opponent reply {reply} wins before X can complete the tactic"
        )
        winning_reply_exists = False
        for row in range(after_reply.board.size):
            for column in range(after_reply.board.size):
                if after_reply.board.cells[row][column] != EMPTY:
                    continue
                candidate = after_reply.copy()
                candidate.make_move(row, column)
                if candidate.result is GameResult.X_WINS:
                    winning_reply_exists = True
                    break
            if winning_reply_exists:
                break
        assert winning_reply_exists, f"opponent reply {reply} escaped both threats"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"scenario_tag": ""}, "scenario_tag"),
        ({"seed": True}, "seed"),
        ({"side_to_move": 0}, "side_to_move"),
        ({"medium_gate": 1}, "medium_gate"),
        ({"accepted_moves": frozenset()}, "accepted_moves"),
        ({"moves": ((0, 0), (0, 0))}, "move"),
        ({"accepted_moves": frozenset({(9, 9)})}, "accepted"),
    ],
)
def test_fixture_rejects_invalid_contract(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(tactical_fixtures()[0], **changes)


def test_release_gates_cover_supported_medium_and_complete_search_corpus():
    fixtures = tactical_fixtures()
    results = run_tactical_release_gates(fixtures)

    assert results
    assert all(result.passed for result in results)
    assert {result.fixture for result in results if result.agent == "hard"} == {
        fixture.name for fixture in fixtures
    }
    assert {result.fixture for result in results if result.agent == "expert"} == {
        fixture.name for fixture in fixtures
    }
    medium_tags = {
        result.scenario_tag for result in results if result.agent == "medium"
    }
    assert medium_tags == {
        fixture.scenario_tag for fixture in fixtures if fixture.medium_gate
    }
    hard = [result for result in results if result.agent == "hard"]
    expert = [result for result in results if result.agent == "expert"]
    assert all(result.deadline_seconds is None for result in hard)
    assert all(result.agent_class == "MinimaxAgent" for result in hard)
    assert all(result.configured_depth == HARD_SEARCH_DEPTH for result in hard)
    assert all(result.agent_class == "ExpertAgent" for result in expert)
    assert all(result.configured_depth == EXPERT_SEARCH_MAX_DEPTH for result in expert)
    assert all(result.deadline_seconds is None for result in expert)


def test_fixture_defaults_to_x_to_move_for_this_release_corpus():
    assert {fixture.side_to_move for fixture in tactical_fixtures()} == {PLAYER_X}
