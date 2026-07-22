import json

import pytest

from analytics import report_io


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, 1), (7, 7)],
)
def test_positive_integer_returns_positive_integers(value, expected):
    assert report_io.positive_integer("count", value) == expected


@pytest.mark.parametrize("value", [True, 0, -1, 1.0, "1"])
def test_positive_integer_rejects_values_that_are_not_positive_integers(value):
    with pytest.raises(ValueError, match="count must be a positive integer"):
        report_io.positive_integer("count", value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, 0), (7, 7)],
)
def test_nonnegative_integer_returns_nonnegative_integers(value, expected):
    assert report_io.nonnegative_integer("warmup", value) == expected


@pytest.mark.parametrize("value", [True, -1, 1.0, "1"])
def test_nonnegative_integer_rejects_values_that_are_not_nonnegative_integers(value):
    with pytest.raises(ValueError, match="warmup must be a non-negative integer"):
        report_io.nonnegative_integer("warmup", value)


def test_write_json_serializes_strict_sorted_json_and_atomically_replaces(tmp_path):
    destination = tmp_path / "nested" / "report.json"

    report_io.write_json(destination, {"z": 1, "a": [True, None]})

    assert destination.read_text(encoding="utf-8") == (
        '{\n  "a": [\n    true,\n    null\n  ],\n  "z": 1\n}\n'
    )
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "a": [True, None],
        "z": 1,
    }
    assert list(destination.parent.iterdir()) == [destination]


def test_write_json_rejects_non_finite_values_without_creating_a_destination(tmp_path):
    destination = tmp_path / "nested" / "report.json"

    with pytest.raises(ValueError, match="Out of range float values"):
        report_io.write_json(destination, {"value": float("nan")})

    assert not destination.exists()
    assert not destination.parent.exists()


def test_write_json_pre_replace_failure_preserves_destination_and_cleans_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "report.json"
    original = b'{"existing": true}\n'
    destination.write_bytes(original)
    replace_called = False

    def fail_fsync(file_descriptor):
        raise OSError("forced pre-replace failure")

    def record_replace(source, target):
        nonlocal replace_called
        replace_called = True

    monkeypatch.setattr(report_io.os, "fsync", fail_fsync)
    monkeypatch.setattr(report_io.os, "replace", record_replace)

    with pytest.raises(OSError, match="forced pre-replace failure"):
        report_io.write_json(destination, {"schema_version": 1})

    assert replace_called is False
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]


def test_write_json_replace_failure_preserves_destination_and_cleans_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "report.json"
    original = b'{"existing": true}\n'
    destination.write_bytes(original)
    replacement_source = None

    def fail_replace(source, target):
        nonlocal replacement_source
        replacement_source = source
        raise OSError("forced replace failure")

    monkeypatch.setattr(report_io.os, "replace", fail_replace)

    with pytest.raises(OSError, match="forced replace failure"):
        report_io.write_json(destination, {"schema_version": 1})

    assert replacement_source is not None
    assert replacement_source.parent == destination.parent
    assert not replacement_source.exists()
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]
