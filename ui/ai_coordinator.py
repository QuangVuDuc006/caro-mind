"""Single-worker, generation-safe background AI coordination."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, Lock
from typing import Protocol

from ai.models import AIDecision
from game.game_state import GameState


class AIAgent(Protocol):
    """The narrow agent contract required by the background worker."""

    def choose_move(self, state: GameState) -> AIDecision:
        """Choose one move from the worker-owned state."""


@dataclass(frozen=True, slots=True)
class AIError:
    """Serializable background failure details safe to surface in the UI."""

    exception_type: str
    message: str


@dataclass(frozen=True, slots=True)
class AIRequest:
    """One immutable generation paired with a private state and agent."""

    generation: int
    state: GameState
    agent: AIAgent
    cancellation_event: Event


@dataclass(frozen=True, slots=True)
class AIResult:
    """A completed decision or a structured worker error."""

    generation: int
    decision: AIDecision | None
    error: AIError | None


class AICoordinator:
    """Run at most one AI request while keeping the UI thread nonblocking."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="caromind-ai",
        )
        self._lock = Lock()
        self._generation = 0
        self._future: Future[AIResult] | None = None
        self._cancellation_event: Event | None = None
        self._closed = False
        self._shutdown_complete = Event()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def pending(self) -> bool:
        with self._lock:
            return self._future is not None

    @property
    def has_result(self) -> bool:
        with self._lock:
            return self._future is not None and self._future.done()

    def submit(self, state: GameState, agent: AIAgent) -> int:
        """Submit an agent against a private copy and return its generation."""

        private_state = state.copy()
        with self._lock:
            if self._closed:
                raise RuntimeError("the AI coordinator is closed")
            if self._future is not None:
                raise RuntimeError("an AI request is already pending")
            self._generation += 1
            cancellation_event = Event()
            request = AIRequest(
                self._generation,
                private_state,
                agent,
                cancellation_event,
            )
            self._cancellation_event = cancellation_event
            self._future = self._executor.submit(self._run_request, request)
            return request.generation

    def poll(self) -> AIResult | None:
        """Return one finished result immediately, or ``None`` while pending."""

        with self._lock:
            future = self._future
            if future is None or not future.done():
                return None
            self._future = None
            self._cancellation_event = None
        return future.result()

    def invalidate(self) -> int:
        """Advance the current generation so earlier results become stale."""

        with self._lock:
            if not self._closed:
                self._generation += 1
            future = self._future
            cancellation_event = self._cancellation_event
            self._future = None
            self._cancellation_event = None
            if cancellation_event is not None:
                cancellation_event.set()
            if future is not None:
                future.cancel()
            return self._generation

    def is_current(self, result: AIResult) -> bool:
        with self._lock:
            return not self._closed and result.generation == self._generation

    def close(self) -> None:
        """Stop the owned worker exactly once and wait for its thread to exit."""

        with self._lock:
            owns_shutdown = not self._closed
            if owns_shutdown:
                self._closed = True
                self._generation += 1
                if self._cancellation_event is not None:
                    self._cancellation_event.set()
        if not owns_shutdown:
            self._shutdown_complete.wait()
            return
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self._shutdown_complete.set()

    @staticmethod
    def _run_request(request: AIRequest) -> AIResult:
        try:
            cancellable = getattr(request.agent, "choose_move_cancellable", None)
            if callable(cancellable):
                decision = cancellable(
                    request.state,
                    request.cancellation_event,
                )
            else:
                decision = request.agent.choose_move(request.state)
        except Exception as error:  # The error is data crossing the thread boundary.
            return AIResult(
                generation=request.generation,
                decision=None,
                error=AIError(type(error).__name__, str(error)),
            )
        return AIResult(
            generation=request.generation,
            decision=decision,
            error=None,
        )


__all__ = ["AICoordinator", "AIError", "AIRequest", "AIResult"]
