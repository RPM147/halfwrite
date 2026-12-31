# Changelog

## 0.2.0

- Fixed a false pass: a `check` that is an `async def` or a generator never ran, and the test passed. This is now an `InconclusiveError`, for `run`, `setup` and `check_done` too.
- Fixed a false pass: a `check` that returns numpy's `False` now fails.
- Broken saves of large files are found instead of ending in a `StateLimitError`: the states in which all unsynced data is lost are checked first.
- macOS: `fcntl.fcntl(fd, fcntl.F_FULLFSYNC)` counts as a sync.

## 0.1.0

First release.

- `crash_safety` pytest fixture and `check_crash_safety` function.
- Crash models `kill` (process dies) and `power` (machine dies).
- Failure report with the simplest failing state, the lost operations and a hint.
- Inconclusive result for file operations that cannot be followed.
- Demo: `python -m halfwrite`.
