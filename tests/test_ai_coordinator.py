from threading import Event, Thread, enumerate as enumerate_threads
from time import monotonic

from ai.models import AIDecision, SearchMetrics
from ai.minimax_agent import MinimaxAgent
from ai.random_agent import RandomAgent
from game.game_state import GameState
from ui.ai_coordinator import AICoordinator, AIError, AIResult


def _decision(move: tuple[int, int]) -> AIDecision:
    return AIDecision(
        move=move,
        evaluation=42.0,
        candidates=(),
        metrics=SearchMetrics(),
        principal_variation=(move,),
        agent_name="test-agent",
    )


class _InstantAgent:
    def __init__(self, move: tuple[int, int]) -> None:
        self.move = move
        self.received_state: GameState | None = None

    def choose_move(self, state: GameState) -> AIDecision:
        self.received_state = state
        return _decision(self.move)


class _BlockingAgent(_InstantAgent):
    def __init__(self, move: tuple[int, int]) -> None:
        super().__init__(move)
        self.entered = Event()
        self.release = Event()
        self.completed = Event()

    def choose_move(self, state: GameState) -> AIDecision:
        self.entered.set()
        assert self.release.wait(1.0)
        decision = super().choose_move(state)
        self.completed.set()
        return decision


class _FailingAgent:
    def choose_move(self, state: GameState) -> AIDecision:
        raise RuntimeError("search exploded")


class _BlockingRandomAgent(RandomAgent):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.chosen = Event()
        self.release = Event()

    def choose_move(self, state: GameState) -> AIDecision:
        decision = super().choose_move(state)
        self.chosen.set()
        assert self.release.wait(1.0)
        return decision


def _wait_for_result(coordinator: AICoordinator):
    deadline = monotonic() + 1.0
    wake = Event()
    while monotonic() < deadline:
        result = coordinator.poll()
        if result is not None:
            return result
        wake.wait(0.002)
    raise AssertionError("AI result did not become available")


def test_coordinator_returns_decision_with_generation_from_private_copy():
    coordinator = AICoordinator()
    state = GameState()
    state.make_move(7, 7)
    agent = _InstantAgent((7, 8))
    try:
        generation = coordinator.submit(state, agent)
        result = _wait_for_result(coordinator)

        assert result.generation == generation
        assert result.decision == _decision((7, 8))
        assert result.error is None
        assert coordinator.is_current(result)
        assert agent.received_state is not state
        assert agent.received_state is not None
        agent.received_state.make_move(7, 8)
        assert state.board.occupied_count == 1
    finally:
        coordinator.close()


def test_cancelled_generation_result_is_invisible_and_stale_validation_remains():
    coordinator = AICoordinator()
    agent = _BlockingAgent((7, 7))
    try:
        old = coordinator.submit(GameState(), agent)
        assert agent.entered.wait(1.0)
        coordinator.invalidate()
        agent.release.set()

        assert agent.completed.wait(1.0)
        assert coordinator.poll() is None
        assert not coordinator.pending
        stale = AIResult(old, _decision((7, 7)), None)
        assert not coordinator.is_current(stale)
    finally:
        agent.release.set()
        coordinator.close()


def test_invalidation_cancels_bundled_search_and_runs_replacement_generation():
    coordinator = AICoordinator()
    state = GameState()
    for move in ((7, 7), (7, 8), (8, 8), (6, 6), (8, 7), (6, 7)):
        state.make_move(*move)
    live_snapshot = state.snapshot()
    search = MinimaxAgent(
        depth=6,
        use_alpha_beta=False,
        top_k=12,
        time_limit_seconds=None,
    )
    recursive_search_entered = Event()
    cancellation_checkpoint_entered = Event()
    release_checkpoint = Event()
    captured_search_states: list[GameState] = []
    original_search = search._search
    original_check = search._check_deadline

    def instrumented_search(search_state, **kwargs):
        if kwargs["ply"] == 1 and not recursive_search_entered.is_set():
            captured_search_states.append(search_state)
            recursive_search_entered.set()
        return original_search(search_state, **kwargs)

    def synchronized_checkpoint(deadline):
        if (
            recursive_search_entered.is_set()
            and not cancellation_checkpoint_entered.is_set()
        ):
            cancellation_checkpoint_entered.set()
            assert release_checkpoint.wait(1.0)
        original_check(deadline)

    search._search = instrumented_search
    search._check_deadline = synchronized_checkpoint

    try:
        stale_generation = coordinator.submit(state, search)
        assert cancellation_checkpoint_entered.wait(1.0)

        invalidated_generation = coordinator.invalidate()
        replacement_generation = coordinator.submit(state, _InstantAgent((5, 5)))
        release_checkpoint.set()
        result = _wait_for_result(coordinator)

        assert stale_generation < invalidated_generation < replacement_generation
        assert result.generation == replacement_generation
        assert result.decision == _decision((5, 5))
        assert coordinator.is_current(result)
        assert state.snapshot() == live_snapshot
        assert captured_search_states[0].snapshot() == live_snapshot
    finally:
        release_checkpoint.set()
        coordinator.close()


def test_poll_is_nonblocking_and_only_one_request_can_be_pending():
    coordinator = AICoordinator()
    agent = _BlockingAgent((7, 7))
    try:
        coordinator.submit(GameState(), agent)
        assert agent.entered.wait(1.0)

        started = monotonic()
        assert coordinator.poll() is None
        assert monotonic() - started < 0.1
        assert coordinator.pending

        try:
            coordinator.submit(GameState(), _InstantAgent((7, 7)))
        except RuntimeError as error:
            assert str(error) == "an AI request is already pending"
        else:
            raise AssertionError("a second request was accepted")
    finally:
        agent.release.set()
        coordinator.close()


def test_agent_exception_is_returned_as_structured_error():
    coordinator = AICoordinator()
    try:
        generation = coordinator.submit(GameState(), _FailingAgent())
        result = _wait_for_result(coordinator)

        assert result.generation == generation
        assert result.decision is None
        assert result.error == AIError("RuntimeError", "search exploded")
    finally:
        coordinator.close()


def test_close_is_idempotent_and_stops_worker_thread():
    coordinator = AICoordinator()
    coordinator.submit(GameState(), _InstantAgent((7, 7)))
    _wait_for_result(coordinator)

    coordinator.close()
    coordinator.close()

    assert not any(
        thread.name.startswith("caromind-ai") for thread in enumerate_threads()
    )


def test_concurrent_close_callers_wait_for_the_same_shutdown():
    coordinator = AICoordinator()
    agent = _BlockingAgent((7, 7))
    owner_returned = Event()
    follower_started = Event()
    follower_returned = Event()

    coordinator.submit(GameState(), agent)
    assert agent.entered.wait(1.0)

    owner = Thread(
        target=lambda: (coordinator.close(), owner_returned.set()),
        name="close-owner",
    )
    owner.start()
    deadline = monotonic() + 1.0
    wake = Event()
    while not coordinator._closed and monotonic() < deadline:
        wake.wait(0.002)
    assert coordinator._closed

    def follow_close() -> None:
        follower_started.set()
        coordinator.close()
        follower_returned.set()

    follower = Thread(target=follow_close, name="close-follower")
    follower.start()
    assert follower_started.wait(1.0)

    try:
        assert not owner_returned.is_set()
        assert not follower_returned.wait(0.05)
    finally:
        agent.release.set()
        owner.join(1.0)
        follower.join(1.0)

    assert owner_returned.wait(1.0)
    assert follower_returned.wait(1.0)
    assert not owner.is_alive()
    assert not follower.is_alive()
    assert not any(
        thread.name.startswith("caromind-ai") for thread in enumerate_threads()
    )


def test_generation_is_monotonic_across_submit_and_invalidate():
    coordinator = AICoordinator()
    try:
        first = coordinator.submit(GameState(), _InstantAgent((7, 7)))
        _wait_for_result(coordinator)
        invalidated = coordinator.invalidate()
        second = coordinator.submit(GameState(), _InstantAgent((7, 7)))

        assert first < invalidated < second
    finally:
        coordinator.close()


def test_discarded_seeded_request_does_not_change_replacement_choice():
    state = GameState()
    state.make_move(7, 7)
    expected = RandomAgent(seed=1).choose_move(state.copy()).move
    agent = _BlockingRandomAgent(seed=1)
    coordinator = AICoordinator()
    try:
        coordinator.submit(state, agent)
        assert agent.chosen.wait(1.0)
        coordinator.invalidate()
        agent.release.set()

        coordinator.submit(state, agent)
        result = _wait_for_result(coordinator)

        assert result.decision is not None
        assert result.decision.move == expected
    finally:
        agent.release.set()
        coordinator.close()
