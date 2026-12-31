# Changelog

## 0.1.0

First release.

- `crash_safety` pytest fixture and `check_crash_safety` function.
- Crash models `kill` (process dies) and `power` (machine dies).
- Failure report with the simplest failing state, the lost operations and a hint.
- Inconclusive result for file operations that cannot be followed.
- Demo: `python -m halfwrite`.
