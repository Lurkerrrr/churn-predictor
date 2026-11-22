import subprocess
import sys

import churn


def test_package_exposes_version():
    assert isinstance(churn.__version__, str)
    assert churn.__version__.count(".") == 2


def test_package_runs_as_a_program():
    result = subprocess.run(
        [sys.executable, "-m", "churn", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "usage: churn" in result.stdout
    for command in ("eda", "compare", "train", "evaluate", "segment", "predict"):
        assert command in result.stdout
