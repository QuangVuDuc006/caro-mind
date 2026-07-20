import pytest

from ai.transposition_table import BoundType, TranspositionEntry, TranspositionTable


def _entry(depth: int, score: float = 0.0) -> TranspositionEntry:
    return TranspositionEntry(depth, score, BoundType.EXACT, None)


def test_table_keeps_deeper_entry():
    table = TranspositionTable(max_entries=10)
    key = (((0,),), 1, 4)
    deeper = TranspositionEntry(4, 10.0, BoundType.EXACT, (0, 0))

    table.store(key, deeper)
    table.store(key, TranspositionEntry(2, 5.0, BoundType.EXACT, None))

    assert table.get(key) == deeper


def test_table_replaces_same_depth_and_refreshes_fifo_position():
    table = TranspositionTable(max_entries=2)
    table.store(("old",), _entry(2, 1.0))
    table.store(("other",), _entry(1, 2.0))

    table.store(("old",), _entry(2, 3.0))
    table.store(("new",), _entry(1, 4.0))

    assert table.get(("old",)) == _entry(2, 3.0)
    assert table.get(("other",)) is None
    assert table.get(("new",)) == _entry(1, 4.0)


def test_table_is_fifo_bounded():
    table = TranspositionTable(max_entries=2)
    for index in range(3):
        table.store((index,), _entry(1, float(index)))

    assert len(table) == 2
    assert table.get((0,)) is None
    assert table.get((1,)) is not None
    assert table.get((2,)) is not None


def test_rejected_shallower_entry_does_not_refresh_fifo_position():
    table = TranspositionTable(max_entries=2)
    table.store(("deep",), _entry(3))
    table.store(("other",), _entry(1))

    table.store(("deep",), _entry(2))
    table.store(("new",), _entry(1))

    assert table.get(("deep",)) is None
    assert table.get(("other",)) is not None


def test_table_clear_removes_all_entries():
    table = TranspositionTable(max_entries=2)
    table.store(("key",), _entry(1))

    table.clear()

    assert len(table) == 0


@pytest.mark.parametrize("max_entries", [0, -1, True, 1.5])
def test_table_rejects_invalid_capacity(max_entries):
    with pytest.raises(ValueError, match="max_entries"):
        TranspositionTable(max_entries=max_entries)
