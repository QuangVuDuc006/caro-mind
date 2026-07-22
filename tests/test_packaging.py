import ast
import subprocess
import sys
import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_runtime_analytics_does_not_import_ui():
    forbidden_imports: list[str] = []
    for module_path in (PROJECT_ROOT / "analytics").glob("*.py"):
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules = [node.module]
            else:
                continue
            if any(name == "ui" or name.startswith("ui.") for name in imported_modules):
                forbidden_imports.append(module_path.name)

    assert forbidden_imports == []


def test_setuptools_flat_layout_discovery_is_explicit():
    metadata = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    setuptools = metadata["tool"]["setuptools"]
    assert setuptools["packages"] == ["game", "ai", "analytics", "ui"]
    assert setuptools["py-modules"] == ["main", "config"]
    assert metadata["project"]["requires-python"] == ">=3.11"
    assert metadata["project"]["readme"] == "README.md"
    assert metadata["project"]["description"]
    assert metadata["project"]["dependencies"] == ["pygame>=2.5,<3"]
    assert metadata["project"]["scripts"] == {"caromind": "main:main"}
    assert set(metadata["project"]["optional-dependencies"]["dev"]) == {
        "build>=1.2,<2",
        "mypy>=1.10,<2",
        "pip-audit>=2.10,<3",
        "pytest>=9.0.3,<10",
        "pytest-cov>=5,<7",
        "ruff>=0.12,<1",
    }


def test_runtime_and_development_requirements_are_separated():
    runtime = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    development = (PROJECT_ROOT / "requirements-dev.txt").read_text(encoding="utf-8")

    assert runtime.strip() == "pygame>=2.5,<3"
    assert "-r requirements.txt" in development
    for tool in ("build", "mypy", "pip-audit", "pytest", "pytest-cov", "ruff"):
        assert tool in development


def test_ci_declares_the_release_quality_gates():
    workflow = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )

    for platform in ("ubuntu-latest", "windows-latest"):
        assert platform in workflow
    for version in ('"3.11"', '"3.12"'):
        assert version in workflow
    for command in (
        "python -m ruff check .",
        "python -m ruff format --check .",
        "git show --check --oneline -m HEAD",
        "python -m compileall -q .",
        "python -m pytest --cov --cov-report=term-missing",
        "python -m mypy",
        "python -m build --no-isolation",
        "python -m pip install --force-reinstall --no-deps dist/caromind_ai-1.0.0-py3-none-any.whl",
        "caromind --help",
        "app.render()",
    ):
        assert command in workflow

    assert "Path('reports/generated').mkdir(parents=True, exist_ok=True)" in workflow


def test_ci_dependencies_and_actions_are_immutably_pinned():
    metadata = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    workflow = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    lock = (PROJECT_ROOT / "requirements-ci.txt").read_text(encoding="utf-8")

    assert metadata["build-system"]["requires"] == ["setuptools==83.0.0"]
    assert "actions/checkout@11d5960a326750d5838078e36cf38b85af677262" in workflow
    assert "actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065" in workflow
    assert "pip install --require-hashes -r requirements-ci.txt" in workflow
    assert "python -m pip_audit" in workflow
    assert "--hash=sha256:" in lock
    assert "pygame==2.6.1" in lock
    assert "pytest==9.0.3" in lock
    assert "pip==26.1.2" in lock
    assert "setuptools==83.0.0" in lock
    assert "ruff==0.15.22" in lock


def test_repository_declares_consistent_text_endings():
    attributes = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")

    assert "*.py text eol=lf" in attributes
    assert "*.md text eol=lf" in attributes
    assert "*.json text eol=lf" in attributes
    assert "*.yml text eol=lf" in attributes
    assert "*.txt text eol=lf" in attributes
    assert "*.in text eol=lf" in attributes
    assert ".gitignore text eol=lf" in attributes
    assert ".editorconfig text eol=lf" in attributes
    assert "*.bat text eol=crlf" in attributes


def test_game_controller_import_does_not_load_pygame():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import ui.game_controller; "
                "assert 'pygame' not in sys.modules"
            ),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
