import multiprocessing
import sys

import pytest

# Python calls fork unsafe on macOS, where system libraries may start threads: fork on Linux only.
START_METHODS = [
    method
    for method in multiprocessing.get_all_start_methods()
    if method != "fork" or sys.platform.startswith("linux")
]


@pytest.mark.parametrize("start_method", START_METHODS)
def test_build_target_runs_in_a_child_under_start_method(start_method, tmp_path):
    """The native build runs in a child process, which every start method must be able to launch.

    spawn and forkserver pickle the target by name. The child reports back through the queue;
    a missing work dir makes it fail fast, before any native build work.
    """
    pytest.importorskip("leann_backend_diskann._diskannpy")
    from leann_backend_diskann import diskann_backend

    ctx = multiprocessing.get_context(start_method)
    queue = ctx.Queue()
    missing_dir = str(tmp_path / "missing")
    args = (missing_dir, None, "data.bin", "index", 64, 32, 0.1, 0.1, 1, 0, queue)
    proc = ctx.Process(target=diskann_backend._run_build, args=args)
    proc.start()
    proc.join(timeout=120)

    assert proc.exitcode == 0
    ok, message = queue.get(timeout=10)
    assert not ok
    assert "missing" in message
