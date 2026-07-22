import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module", ["main", "analytics.evaluation", "analytics.benchmark"]
)
def test_cli_help(module):
    completed = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert completed.returncode == 0
    assert "usage" in completed.stdout.lower()
