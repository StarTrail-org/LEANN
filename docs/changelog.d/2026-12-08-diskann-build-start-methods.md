## 2026-12-08: DiskANN builds under the spawn and forkserver start methods

- Since #291 the DiskANN build runs in a child process, so that a native exit becomes a
  Python error. Its target was a function nested inside `DiskannBuilder.build`, which only
  the `fork` start method can start: `spawn` and `forkserver` pickle the target, and the
  build failed with `Can't pickle local object 'DiskannBuilder.build.<locals>._run_build'`.
  `spawn` is Python's default on macOS and Windows, and `forkserver` on Linux from
  Python 3.14.
- The target is now a module-level function. The child process and its error reporting are
  unchanged. `tests/test_diskann_start_methods.py` starts it in a child under every start
  method the platform offers (`fork` on Linux only), in CI too.
