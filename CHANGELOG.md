# Changelog

## 0.5.0

- Hard links are followed: backups with `os.link`, and publishing a file without overwriting another one.
- Symbolic links with a relative target are followed: for example switching `current` from one version to the next. Absolute targets and targets with `..` stay inconclusive.
- Windows: paths through junctions, short names and `\\?\` paths are resolved as Windows resolves them. Files whose stored name is ambiguous there, such as `NUL` or a name that ends in a dot or space, are inconclusive.
- The message for untracked changes says what to do about `numpy.save` and other native code.

## 0.4.0

- New argument `recover`: what your application does when it starts again. It runs before every check, and is itself tested with a second crash during or after it.
- The report shows both crashes in one timeline.

## 0.3.0

- Files may be saved from worker threads: `threading.Thread`, `ThreadPoolExecutor`, `asyncio.to_thread`. The observed order of operations is tested. Threads that are still alive when `run` returns make the result inconclusive.
- A test waits for file operations that a thread of an earlier test has not finished yet. If they take longer than a second, the result is inconclusive and names the thread.
- Reports say how many threads were involved, if more than one.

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
