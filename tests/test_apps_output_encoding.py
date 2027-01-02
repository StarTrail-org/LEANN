"""Example apps must not crash when their output is piped with a narrow encoding."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_code_rag_help_with_cp1252_output():
    # code_rag prints emoji before parsing arguments, so --help is enough.
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "apps" / "code_rag.py"), "--help"],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        cwd=REPO_ROOT,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert "\U0001f4bb" in result.stdout.decode("utf-8")
