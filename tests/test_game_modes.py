import importlib
from dataclasses import replace
from threading import Event, Thread
from time import monotonic

import pytest

from ai.models import AIDecision, CandidateScore, SearchMetrics
from ai.random_agent import RandomAgent
from game.constants import PLAYER_O, PLAYER_X
from game.errors import GameFinishedError, WrongTurnError
from game.game_state import GameMode, GameResult
from ui.pygame_app import GameController


def _decision(move: tuple[int, int], *, agent_name: str = "test-ai") -> AIDecision:
    return AIDecision(
        move=move,
        evaluation=7.5,
        candidates=(CandidateScore(move, 7.5),),
        metrics=SearchMetrics(
            depth=2,
            nodes=11,
            prunes=3,
            table_hits=1,
            elapsed_seconds=0.01,
        ),
        principal_variation=(move,),
        agent_name=agent_name,
    )


class _BlockingAgent:
    def __init__(self, move: tuple[int, int]) -> None:
        self.move = move
        self.entered = Event()
        self.release = Event()
        self.completed = Event()
        self.calls = 0

    def choose_move(self, state):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(1.0)
        decision = _decision(self.move)
        self.completed.set()
        return decision


class _Logger:
    def __init__(self) -> None:
        self.records = []

    def append(self, record) -> None:
        self.records.append(record)


class _FailingLogger:
    def __init__(self) -> None:
        self.calls = 0

    def append(self, record) -> None:
        self.calls += 1
        raise RuntimeError("disk service unavailable")


class _FailingAgent:
    def choose_move(self, state):
        raise RuntimeError("search failed")


class _MalformedMetricsAgent:
    def choose_move(self, state):
        return AIDecision(
            move=(7, 7),
            evaluation=1.0,
            candidates=(CandidateScore((7, 7), 1.0),),
            metrics=SearchMetrics(nodes="bad"),
            principal_variation=((7, 7),),
            agent_name="malformed",
        )


class _DecisionAgent:
    def __init__(self, decision: AIDecision) -> None:
        self.decision = decision

    def choose_move(self, state):
        return self.decision


def _wait_until(predicate) -> None:
    deadline = monotonic() + 1.0
    wake = Event()
    while monotonic() < deadline:
        if predicate():
            return
        wake.wait(0.002)
    raise AssertionError("condition was not reached")


def test_human_vs_ai_undo_removes_pair_when_available():
    controller = GameController(mode=GameMode.HUMAN_VS_AI, difficulty="easy")
    try:
        controller.apply_human_move(7, 7)
        controller.apply_ai_decision(_decision((7, 8)))
        controller.undo()

        assert controller.state.board.occupied_count == 0
        assert controller.state.current_player == PLAYER_X
    finally:
        controller.close()


def test_human_o_pending_undo_preserves_ai_opening_and_discards_response():
    agent = _BlockingAgent((7, 9))
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        human_side=PLAYER_O,
        agents={PLAYER_X: agent},
    )
    try:
        controller.apply_ai_decision(_decision((7, 7)))
        controller.apply_human_move(7, 8)
        assert controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)

        controller.undo()

        assert tuple(move.position for move in controller.state.board.moves) == (
            (7, 7),
        )
        assert controller.state.current_player == PLAYER_O
        assert controller.last_decision is None

        agent.release.set()
        assert agent.completed.wait(1.0)
        assert not controller.poll_ai_result()
        assert tuple(move.position for move in controller.state.board.moves) == (
            (7, 7),
        )
        assert controller.state.current_player == PLAYER_O
        assert controller.last_decision is None
    finally:
        agent.release.set()
        controller.close()


def test_repeated_pending_undo_removes_the_remaining_opening_without_stale_apply():
    agent = _BlockingAgent((7, 9))
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        human_side=PLAYER_O,
        agents={PLAYER_X: agent},
    )
    try:
        controller.apply_ai_decision(_decision((7, 7)))
        controller.apply_human_move(7, 8)
        assert controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)

        controller.undo()
        controller.undo()
        agent.release.set()
        assert agent.completed.wait(1.0)

        assert not controller.poll_ai_result()
        assert controller.state.board.occupied_count == 0
        assert controller.state.current_player == PLAYER_X
    finally:
        agent.release.set()
        controller.close()


def test_human_clicks_are_rejected_during_the_ai_turn():
    controller = GameController(mode=GameMode.HUMAN_VS_AI)
    try:
        controller.apply_human_move(7, 7)

        with pytest.raises(WrongTurnError, match="AI"):
            controller.apply_human_move(7, 8)
    finally:
        controller.close()


def test_human_can_choose_o_and_ai_owns_the_opening_turn():
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        human_side=PLAYER_O,
    )
    try:
        assert not controller.is_human_turn
        controller.apply_ai_decision(_decision((7, 7)))
        assert controller.is_human_turn
    finally:
        controller.close()


def test_ai_vs_ai_advances_one_decision_at_a_time_and_can_pause():
    controller = GameController(mode=GameMode.AI_VS_AI)
    try:
        controller.apply_ai_decision(_decision((7, 7)))
        controller.toggle_pause()

        assert controller.state.board.occupied_count == 1
        assert controller.paused
        assert not controller.schedule_ai_if_needed()
    finally:
        controller.close()


def test_ai_vs_ai_undo_removes_one_move_and_pauses():
    controller = GameController(mode=GameMode.AI_VS_AI)
    try:
        controller.apply_ai_decision(_decision((7, 7)))
        controller.apply_ai_decision(_decision((7, 8)))
        controller.undo()

        assert controller.state.board.occupied_count == 1
        assert controller.paused
    finally:
        controller.close()


def test_restart_discards_visible_decision_and_pending_generation():
    controller = GameController(mode=GameMode.AI_VS_AI)
    try:
        controller.apply_ai_decision(_decision((7, 7)))
        previous_generation = controller.coordinator.generation
        controller.restart()

        assert controller.last_decision is None
        assert controller.coordinator.generation > previous_generation
        assert controller.state.board.occupied_count == 0
    finally:
        controller.close()


def test_scheduler_starts_at_most_one_background_job():
    agent = _BlockingAgent((7, 7))
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        assert controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)
        assert not controller.schedule_ai_if_needed()
        assert agent.calls == 1
    finally:
        agent.release.set()
        controller.close()


def test_concurrent_controller_close_callers_wait_for_worker_shutdown():
    agent = _BlockingAgent((7, 7))
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    owner_returned = Event()
    follower_started = Event()
    follower_returned = Event()
    assert controller.schedule_ai_if_needed()
    assert agent.entered.wait(1.0)

    owner = Thread(
        target=lambda: (controller.close(), owner_returned.set()),
        name="controller-close-owner",
    )
    owner.start()
    _wait_until(lambda: controller._closed)

    def follow_close() -> None:
        follower_started.set()
        controller.close()
        follower_returned.set()

    follower = Thread(target=follow_close, name="controller-close-follower")
    follower.start()
    assert follower_started.wait(1.0)
    try:
        assert not owner_returned.is_set()
        assert not follower_returned.wait(0.05)
    finally:
        agent.release.set()
        owner.join(1.0)
        follower.join(1.0)

    assert owner_returned.is_set()
    assert follower_returned.is_set()
    assert not owner.is_alive()
    assert not follower.is_alive()


def test_restart_discards_a_stale_background_result():
    agent = _BlockingAgent((7, 7))
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)
        controller.restart()
        agent.release.set()
        assert agent.completed.wait(1.0)

        assert not controller.poll_ai_result()
        assert controller.state.board.occupied_count == 0
        assert controller.last_decision is None
    finally:
        agent.release.set()
        controller.close()


def test_completed_ai_result_is_discarded_when_undo_invalidates_before_poll():
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        agents={PLAYER_O: _DecisionAgent(_decision((7, 8)))},
    )
    try:
        controller.apply_human_move(7, 7)
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)

        controller.undo()

        assert not controller.poll_ai_result()
        assert controller.state.board.occupied_count == 0
        assert controller.last_decision is None
    finally:
        controller.close()


@pytest.mark.parametrize(
    ("mode", "size", "difficulty"),
    (
        (GameMode.HUMAN_VS_HUMAN, 15, "easy"),
        (GameMode.HUMAN_VS_AI, 20, "easy"),
        (GameMode.HUMAN_VS_AI, 15, "medium"),
    ),
    ids=("mode", "size", "difficulty"),
)
def test_each_setup_change_discards_pending_ai_result(mode, size, difficulty):
    agent = _BlockingAgent((7, 8))
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        difficulty="easy",
        agents={PLAYER_O: agent},
    )
    try:
        controller.apply_human_move(7, 7)
        assert controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)

        controller.configure(
            mode=mode,
            size=size,
            human_side=PLAYER_X,
            difficulty=difficulty,
        )
        agent.release.set()
        assert agent.completed.wait(1.0)

        assert not controller.poll_ai_result()
        assert controller.state.mode is mode
        assert controller.state.board.size == size
        assert controller.difficulty == difficulty
        assert controller.state.board.occupied_count == 0
    finally:
        agent.release.set()
        controller.close()


def test_controller_rejects_current_generation_it_did_not_submit():
    controller = GameController(mode=GameMode.AI_VS_AI)
    try:
        controller.coordinator.submit(
            controller.state,
            _DecisionAgent(_decision((7, 7))),
        )
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
        assert controller.state.board.occupied_count == 0
        assert controller.last_decision is None
    finally:
        controller.close()


def test_controller_update_and_schedule_are_no_ops_after_close():
    controller = GameController(mode=GameMode.AI_VS_AI)
    controller.close()

    assert not controller.schedule_ai_if_needed()
    controller.update()


def test_seeded_easy_restart_matches_a_fresh_same_seed_position():
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        difficulty="easy",
        seed=0,
    )
    try:
        controller.apply_human_move(7, 7)
        first = controller.agents[PLAYER_O].choose_move(controller.state.copy()).move

        controller.restart()
        controller.apply_human_move(7, 7)
        restarted = (
            controller.agents[PLAYER_O].choose_move(controller.state.copy()).move
        )
        fresh = RandomAgent(seed=1).choose_move(controller.state.copy()).move

        assert first == restarted == fresh
    finally:
        controller.close()


def test_setup_change_discards_active_result_without_overwriting_new_setup():
    agent = _BlockingAgent((7, 7))
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        assert controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)
        controller.configure(
            mode=GameMode.HUMAN_VS_AI,
            size=20,
            human_side=PLAYER_O,
            difficulty="medium",
        )
        agent.release.set()
        assert agent.completed.wait(1.0)

        assert not controller.poll_ai_result()
        assert controller.state.mode is GameMode.HUMAN_VS_AI
        assert controller.state.board.size == 20
        assert controller.state.board.occupied_count == 0
        assert controller.human_side == PLAYER_O
        assert controller.difficulty == "medium"
        assert controller.last_decision is None
    finally:
        agent.release.set()
        controller.close()


def test_pause_discards_active_result_without_changing_board_or_view():
    agent = _BlockingAgent((7, 7))
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        assert controller.schedule_ai_if_needed()
        assert agent.entered.wait(1.0)
        controller.toggle_pause()
        agent.release.set()
        assert agent.completed.wait(1.0)

        assert not controller.poll_ai_result()
        assert controller.paused
        assert controller.state.board.occupied_count == 0
        assert controller.last_decision is None
    finally:
        agent.release.set()
        controller.close()


def test_terminal_match_is_logged_exactly_once():
    logger = _Logger()
    controller = GameController(
        mode=GameMode.HUMAN_VS_HUMAN,
        match_logger=logger,
    )
    try:
        for column in range(4):
            controller.apply_human_move(3, column)
            controller.apply_human_move(4, column)
        controller.apply_human_move(3, 4)
        controller.record_terminal_if_needed()
        controller.record_terminal_if_needed()

        assert controller.state.result is GameResult.X_WINS
        assert len(logger.records) == 1
        assert logger.records[0].result == GameResult.X_WINS.value
        assert logger.records[0].moves[-1] == (3, 4)
    finally:
        controller.close()


def test_logged_terminal_match_cannot_be_reopened_by_undo():
    logger = _Logger()
    controller = GameController(
        mode=GameMode.HUMAN_VS_HUMAN,
        match_logger=logger,
    )
    try:
        for column in range(4):
            controller.apply_human_move(3, column)
            controller.apply_human_move(4, column)
        controller.apply_human_move(3, 4)

        with pytest.raises(GameFinishedError, match="Restart"):
            controller.undo()

        assert controller.state.result is GameResult.X_WINS
        assert controller.state.board.occupied_count == 9
        assert len(logger.records) == 1
    finally:
        controller.close()


def test_terminal_logging_failure_is_reported_once_without_breaking_the_game():
    logger = _FailingLogger()
    controller = GameController(
        mode=GameMode.HUMAN_VS_HUMAN,
        match_logger=logger,
    )
    try:
        for column in range(4):
            controller.apply_human_move(3, column)
            controller.apply_human_move(4, column)
        controller.apply_human_move(3, 4)
        controller.record_terminal_if_needed()

        assert controller.state.result is GameResult.X_WINS
        assert logger.calls == 1
        assert controller.background_error == (
            "Match log error · disk service unavailable"
        )
    finally:
        controller.close()


def test_match_log_issue_is_not_retryable_or_clearable_through_toggle_pause():
    logger = _FailingLogger()
    controller = GameController(
        mode=GameMode.HUMAN_VS_HUMAN,
        match_logger=logger,
    )
    try:
        for column in range(4):
            controller.apply_human_move(3, column)
            controller.apply_human_move(4, column)
        controller.apply_human_move(3, 4)
        issue = controller.issue

        assert issue is not None
        assert issue.kind.value == "match_log"
        assert not issue.retryable

        controller.toggle_pause()

        assert controller.issue == issue
        assert controller.background_error == issue.message
    finally:
        controller.close()


def test_background_agent_error_pauses_ai_match_and_retry_recovers():
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: _FailingAgent(), PLAYER_O: _FailingAgent()},
    )
    try:
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)
        assert not controller.poll_ai_result()
        assert controller.paused
        assert "RuntimeError: search failed" in (controller.background_error or "")

        controller.retry_ai()
        assert not controller.paused
        assert controller.background_error is None
    finally:
        controller.close()


def test_worker_issue_is_typed_retryable_and_toggle_pause_retries_it():
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        agents={PLAYER_O: _FailingAgent()},
    )
    try:
        controller.apply_human_move(7, 7)
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)
        assert not controller.poll_ai_result()
        issue = controller.issue

        assert issue is not None
        assert issue.kind.value == "ai"
        assert issue.retryable

        controller.toggle_pause()

        assert controller.issue is None
        assert controller.background_error is None
    finally:
        controller.close()


def test_pygame_module_preserves_game_controller_compatibility_reexport():
    controller_module = importlib.import_module("ui.game_controller")
    pygame_module = importlib.import_module("ui.pygame_app")

    assert pygame_module.GameController is controller_module.GameController


def test_malformed_decision_payload_is_recoverable_and_never_mutates_board():
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: _MalformedMetricsAgent(), PLAYER_O: _MalformedMetricsAgent()},
    )
    try:
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
        assert controller.paused
        assert "metrics.nodes" in (controller.background_error or "")
        assert controller.state.board.occupied_count == 0

        controller.restart()
        assert controller.background_error is None
        assert controller.state.board.occupied_count == 0
    finally:
        controller.close()


@pytest.mark.parametrize(
    ("field", "decision"),
    (
        ("evaluation", replace(_decision((7, 7)), evaluation=10**10_000)),
        (
            "candidate 0 score",
            replace(
                _decision((7, 7)),
                candidates=(CandidateScore((7, 7), 10**10_000),),
            ),
        ),
        (
            "metrics.elapsed_seconds",
            replace(
                _decision((7, 7)),
                metrics=replace(_decision((7, 7)).metrics, elapsed_seconds=10**10_000),
            ),
        ),
    ),
    ids=("evaluation", "candidate-score", "elapsed"),
)
def test_huge_decision_numbers_are_recoverable_without_mutation(field, decision):
    agent = _DecisionAgent(decision)
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
        assert controller.paused
        assert field in (controller.background_error or "")
        assert controller.state.board.occupied_count == 0
        assert controller.last_decision is None
    finally:
        controller.close()


def _invalid_decision(case: str) -> AIDecision:
    decision = _decision((7, 7))
    if case == "duplicate":
        return replace(
            decision,
            candidates=(
                CandidateScore((7, 7), 7.5),
                CandidateScore((7, 7), 7.5),
            ),
        )
    if case == "missing selected":
        return replace(
            decision,
            candidates=(CandidateScore((7, 8), 7.5),),
        )
    if case == "mismatched score":
        return replace(
            decision,
            candidates=(CandidateScore((7, 7), 6.5),),
        )
    if case == "empty pv":
        return replace(decision, principal_variation=())
    if case == "mismatched pv":
        return replace(decision, principal_variation=((7, 8),))
    raise AssertionError(f"unknown case: {case}")


@pytest.mark.parametrize(
    "case",
    ("duplicate", "missing selected", "mismatched score", "empty pv", "mismatched pv"),
)
def test_inconsistent_decision_is_recoverable_without_mutation(case):
    agent = _DecisionAgent(_invalid_decision(case))
    controller = GameController(
        mode=GameMode.AI_VS_AI,
        agents={PLAYER_X: agent, PLAYER_O: agent},
    )
    try:
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
        assert controller.paused
        assert controller.background_error is not None
        assert controller.state.board.occupied_count == 0
        assert controller.last_decision is None
    finally:
        controller.close()


def test_occupied_candidate_is_recoverable_without_mutation():
    controller = GameController(mode=GameMode.AI_VS_AI, difficulty="easy")
    try:
        controller.apply_ai_decision(_decision((7, 7)))
        invalid = replace(
            _decision((7, 8)),
            candidates=(
                CandidateScore((7, 8), 7.5),
                CandidateScore((7, 7), 6.0),
            ),
        )
        controller.agents[PLAYER_O] = _DecisionAgent(invalid)
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
        assert controller.paused
        assert "occupied" in (controller.background_error or "")
        assert tuple(move.position for move in controller.state.board.moves) == (
            (7, 7),
        )
        assert controller.last_decision == _decision((7, 7))
    finally:
        controller.close()


@pytest.mark.parametrize("case", ("repeated", "occupied", "post-terminal"))
def test_illegal_principal_variation_is_recoverable_without_mutation(case):
    controller = GameController(mode=GameMode.AI_VS_AI, difficulty="easy")
    try:
        if case == "repeated":
            decision = replace(
                _decision((7, 7)),
                principal_variation=((7, 7), (7, 7)),
            )
        elif case == "occupied":
            controller.state.make_move(7, 7)
            decision = replace(
                _decision((7, 8)),
                principal_variation=((7, 8), (7, 7)),
            )
        else:
            for column in range(4):
                controller.state.make_move(3, column)
                controller.state.make_move(4, column)
            decision = replace(
                _decision((3, 4)),
                principal_variation=((3, 4), (5, 5)),
            )
        player = controller.state.current_player
        controller.agents[player] = _DecisionAgent(decision)
        before = controller.state.snapshot()
        assert controller.schedule_ai_if_needed()
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
        assert controller.paused
        assert "principal variation" in (controller.background_error or "")
        assert controller.state.snapshot() == before
        assert controller.last_decision is None
    finally:
        controller.close()


@pytest.mark.parametrize("difficulty", ("easy", "medium", "hard", "expert"))
def test_bundled_agents_satisfy_complete_decision_contract(difficulty):
    controller = GameController(
        mode=GameMode.HUMAN_VS_AI,
        human_side=PLAYER_X,
        difficulty=difficulty,
        seed=17,
    )
    try:
        controller.apply_human_move(7, 7)
        decision = controller.agents[PLAYER_O].choose_move(controller.state.copy())
        controller.apply_ai_decision(decision)

        assert controller.state.board.occupied_count == 2
        assert controller.last_decision == decision
    finally:
        controller.close()


def test_setup_change_invalidates_pending_and_rebuilds_agents():
    controller = GameController(mode=GameMode.HUMAN_VS_AI, difficulty="easy")
    try:
        before = controller.coordinator.generation
        controller.configure(
            mode=GameMode.AI_VS_AI,
            size=20,
            human_side=PLAYER_O,
            difficulty="medium",
        )

        assert controller.coordinator.generation > before
        assert controller.state.mode is GameMode.AI_VS_AI
        assert controller.state.board.size == 20
        assert controller.human_side == PLAYER_O
        assert controller.difficulty == "medium"
        assert set(controller.agents) == {PLAYER_X, PLAYER_O}
    finally:
        controller.close()
