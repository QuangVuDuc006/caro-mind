import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_setuptools_flat_layout_discovery_is_explicit():
    metadata = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    setuptools = metadata["tool"]["setuptools"]
    assert setuptools["packages"] == ["game", "ai", "analytics", "ui"]
    assert setuptools["py-modules"] == ["main", "config"]
    assert metadata["project"]["requires-python"] == ">=3.11"
    assert metadata["project"]["dependencies"] == ["pygame>=2.5,<3"]
    assert metadata["project"]["optional-dependencies"]["dev"] == ["pytest>=8,<9"]
