"""Warnings logged during a CLI command must reach the user.

Without ``-v``, the CLI runs build, search, ask and the other heavy commands inside
``suppress_cpp_output``, which points fd 2 at devnull. A logging handler created before
that, as ``logging.basicConfig`` does at import, still holds the old ``sys.stderr``, which
writes to fd 2, so every library warning logged during the command was dropped. That also
hid a deprecation warning that ``leann search`` and ``leann ask`` triggered themselves.
"""

import subprocess
import sys
import textwrap
from typing import Any, cast

# Runs in a fresh interpreter so that fd 2 is the real stderr pipe, not pytest's capture.
SCRIPT = textwrap.dedent(
    """
    import logging
    import os

    from leann.cli import suppress_cpp_output

    logging.basicConfig(format="%(levelname)s:%(message)s", force=True)
    logger = logging.getLogger("leann_backend_test")

    with suppress_cpp_output(True):
        os.write(2, b"native noise\\n")
        logger.warning("inside quiet mode")
    logger.warning("after quiet mode")
    """
)


def test_quiet_mode_drops_native_output_but_keeps_logged_warnings():
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert "native noise" not in result.stderr
    assert "WARNING:inside quiet mode" in result.stderr
    assert "WARNING:after quiet mode" in result.stderr
    assert "Logging error" not in result.stderr


# dill adds this kind of handler, whose stream is always the current sys.stderr. torch imports
# dill when it is installed, so the CLI meets the handler without importing dill itself.
FOLLOWING_HANDLER_SCRIPT = textwrap.dedent(
    """
    import logging
    import sys

    from leann.cli import suppress_cpp_output

    logger = logging.getLogger("dill")
    logger.addHandler(logging._StderrHandler(logging.WARNING))
    logger.propagate = False
    before = sys.stdout, sys.stderr

    with suppress_cpp_output(True):
        logger.warning("inside quiet mode")
    assert (sys.stdout, sys.stderr) == before
    logger.warning("after quiet mode")
    print("command output")
    """
)


def test_quiet_mode_ends_cleanly_with_a_handler_that_follows_sys_stderr():
    result = subprocess.run(
        [sys.executable, "-c", FOLLOWING_HANDLER_SCRIPT],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "command output"
    assert "inside quiet mode" in result.stderr
    assert "after quiet mode" in result.stderr


def test_ask_leaves_recompute_to_the_searcher(monkeypatch):
    # ask() used to pass recompute_embeddings=True to every search, which is the
    # deprecated per-call override, so each question logged a deprecation warning.
    from leann import api

    class StubLLM:
        def ask(self, prompt, **kwargs):
            return "answer"

    class StubSearcher:
        def search(self, query, **kwargs):
            self.kwargs = kwargs
            return []

    monkeypatch.setattr(api, "get_llm", lambda config: StubLLM())
    searcher = StubSearcher()

    api.LeannChat("unused.leann", searcher=cast(Any, searcher)).ask("question")

    assert searcher.kwargs["recompute_embeddings"] is None
