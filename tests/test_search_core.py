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
