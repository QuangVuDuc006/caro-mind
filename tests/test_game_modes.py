from threading import Event
from time import monotonic

import pytest

from ai.models import AIDecision, CandidateScore, SearchMetrics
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
        self.calls = 0

    def choose_move(self, state):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(1.0)
        return _decision(self.move)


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
        _wait_until(lambda: controller.coordinator.has_result)

        assert not controller.poll_ai_result()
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
