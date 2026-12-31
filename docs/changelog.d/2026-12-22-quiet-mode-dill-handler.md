## 2026-12-22: Quiet CLI commands no longer fail when `dill` is installed

- Since the 2026-12-01 entry on library warnings, a command run without `-v` ended with
  `AttributeError: property 'stream' of '_StderrHandler' object has no setter` and exit code 1
  if `dill` was loaded, after it had done its work. torch imports `dill` whenever it is
  installed, and `datasets` installs it, as `uv sync` does for a source checkout.
- `dill` logs through a handler that always writes to the current `sys.stderr`. Quiet mode now
  restores `sys.stderr` before it gives the other handlers their stream back, so it no longer
  tries to set one on that handler.
