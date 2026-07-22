from threading import Event

import pytest

from ai._search_core import (
    _SearchCore,
    _SearchTimeout,
    search_cancellation,
)


def test_search_core_scopes_cooperative_cancellation():
    cancellation = Event()
    cancellation.set()

    with search_cancellation(cancellation):
        with pytest.raises(_SearchTimeout):
            _SearchCore._check_deadline(None)

    _SearchCore._check_deadline(None)


def test_nested_cancellation_restores_outer_context_after_inner_exception():
    class SentinelError(Exception):
        pass

    outer_cancellation = Event()
    outer_cancellation.set()
    inner_cancellation = Event()

    with search_cancellation(outer_cancellation):
        with pytest.raises(SentinelError):
            with search_cancellation(inner_cancellation):
                _SearchCore._check_deadline(None)
                raise SentinelError

        with pytest.raises(_SearchTimeout):
            _SearchCore._check_deadline(None)

    _SearchCore._check_deadline(None)
