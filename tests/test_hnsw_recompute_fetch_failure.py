"""A recompute HNSW search must raise when an embedding-server fetch fails, not abort.

The C++ search fetches distances over ZMQ inside an OpenMP region, where a failed fetch used to
call std::terminate (#208, #432). Each search runs in a subprocess, so a crash fails only its test.
"""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("leann_backend_hnsw")

SUPPORT = Path(__file__).resolve().parent / "support"

# Each passage text is its own embedding (see tests/support/vector_text_hnsw_server.py). A small
# index is enough: every search still makes several fetches.
VECTORS = np.random.default_rng(0).standard_normal((300, 4)).astype(np.float32)

SEARCHER = """
    import numpy as np
    from leann import searcher_base
    from leann.api import LeannSearcher
    from leann.embedding_server_manager import EmbeddingServerManager

    searcher_base.EmbeddingServerManager = lambda backend_module_name: EmbeddingServerManager(
        "vector_text_hnsw_server"
    )
    searcher = LeannSearcher({index!r}, enable_warmup=False, use_daemon=False)
    QUERY = "1,0,0,0"
    expected = [r.id for r in searcher.search(QUERY, top_k=3)]
"""


@pytest.fixture
def index_path(tmp_path):
    from leann.api import LeannBuilder

    path = str(tmp_path / "vectors.leann")
    builder = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=4,
        distance_metric="mips",
        is_recompute=True,
    )
    for vector in VECTORS:
        builder.add_text(",".join(str(v) for v in vector))
    builder.build_index_from_arrays(path, [str(i) for i in range(len(VECTORS))], VECTORS)
    return path


def _run(code: str) -> tuple[int, str, str]:
    paths = [str(SUPPORT), *filter(None, [os.environ.get("PYTHONPATH")])]
    # Files, not pipes: a server left behind by an aborted child would hold a pipe open.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        child = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(code)],
            stdout=out,
            stderr=err,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
            start_new_session=True,
        )
        try:
            child.wait(timeout=300)  # pytest-timeout's limit in pyproject.toml
        finally:
            # A process that aborts leaves behind the embedding server it started.
            if hasattr(os, "killpg"):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
        out.seek(0)
        err.seek(0)
        return child.returncode, out.read().decode(), err.read().decode()


def test_bad_server_reply_raises_and_next_search_works(index_path):
    returncode, stdout, stderr = _run(
        SEARCHER.format(index=index_path)
        + """
    import threading

    import msgpack
    import zmq

    # A server that answers every request with an empty list of distances.
    stub = zmq.Context.instance().socket(zmq.REP)
    port = stub.bind_to_random_port("tcp://127.0.0.1")

    def answer():
        while True:
            stub.recv()
            stub.send(msgpack.packb([[]]))

    threading.Thread(target=answer, daemon=True).start()
    query = np.array([[1, 0, 0, 0]], dtype=np.float32)
    try:
        searcher.backend_impl.search(query, 3, zmq_port=port, recompute_embeddings=True)
    except RuntimeError as e:
        print("raised:", "distance batch fetch failed" in str(e))
    print("next search:", [r.id for r in searcher.search(QUERY, top_k=3)] == expected)
    searcher.cleanup()
    """
    )
    assert returncode == 0, stderr[-2000:]
    # SWIG may print a line of its own when the interpreter exits.
    assert stdout.splitlines()[:2] == ["raised: True", "next search: True"]


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs POSIX interval timers")
def test_search_completes_while_signals_arrive(index_path):
    returncode, stdout, stderr = _run(
        SEARCHER.format(index=index_path)
        + """
    import signal

    # A signal every millisecond for 50 searches, so many arrive while a fetch waits.
    received = []
    signal.signal(signal.SIGALRM, lambda signum, frame: received.append(signum))
    signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
    results = [[r.id for r in searcher.search(QUERY, top_k=3)] for _ in range(50)]
    signal.setitimer(signal.ITIMER_REAL, 0, 0)
    print("signals received:", len(received) > 0)
    print("results unchanged:", all(r == expected for r in results))
    searcher.cleanup()
    """
    )
    assert returncode == 0, stderr[-2000:]
    # SWIG may print a line of its own when the interpreter exits.
    assert stdout.splitlines()[:2] == ["signals received: True", "results unchanged: True"]
