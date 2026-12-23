## 2026-12-23: Fix pytest collection failing on every Linux runner

- `tests/test_emlx_reader.py` imports `apps.email_data.LEANN_email_reader` at module level, which only resolves when the repository root is on `sys.path`. CI runs the `pytest` console script, which — unlike `python -m pytest` — does not put the working directory there, so collection aborted with `ModuleNotFoundError: No module named 'apps'` and the whole suite exited before running. Every `ubuntu-22.04` and `ubuntu-22.04-arm` job failed on every branch, turning unrelated pull requests red.
- It passed on macOS and Windows only through an editable-install side effect that puts the root on `sys.path`, which is why the break looked platform-specific rather than general.
- Set `pythonpath = ["."]` in `[tool.pytest.ini_options]`, mirroring the `extra-paths` that `[tool.ty.environment]` already declares for the type checker. Collection goes from 519 tests / 48 errors to 523 tests / 47 errors — the four `.emlx` tests, and no new errors.
- Main's own CI never reported this: its runs are cancelled by the concurrency group as commits land, so the break was only visible on pull requests.
