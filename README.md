# halfwrite

[![CI](https://github.com/RPM147/halfwrite/actions/workflows/ci.yml/badge.svg)](https://github.com/RPM147/halfwrite/actions/workflows/ci.yml)

**Your save function works. Does it still work if the power goes out halfway through?**

halfwrite is a pytest plugin and a small Python library that answers this question. It records the file operations of your code, builds the disk states that a killed process or a power loss can leave behind, and runs your own check on each of them.

```python
import json, os

def save(path, config):                       # looks atomic, is not
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config))
    os.replace(tmp, path)

def test_save_survives_a_crash(crash_safety):
    crash_safety(
        setup=lambda root: save(root / "config.json", {"mode": "old"}),
        run=lambda root: save(root / "config.json", {"mode": "new"}),
        check=lambda root: json.loads((root / "config.json").read_text()),
    )
```

```
a power loss after step 3 of 3 breaks the check

   1  create  config.tmp
   2  write   config.tmp  15 bytes at 0           LOST: not synced before the crash
   3  rename  config.tmp -> config.json
 >>> power loss

files after the restart:
   config.json  0 bytes (before: 15 bytes)

check failed: JSONDecodeError: Expecting value: line 1 column 1 (char 0)
hint: sync config.tmp (flush, then os.fsync) before renaming it
```

The rename reached the disk, the data did not, and both the old and the new settings are gone. With `flush()` and `os.fsync()` before the rename the test passes.

It runs on Windows, macOS and Linux, in the same process as your tests, and has no dependencies. It needs no root rights, containers or special filesystem.

## Install

```
pip install git+https://github.com/RPM147/halfwrite
```

Python 3.11 or newer. `python -m halfwrite` shows a demo.

## Use

The `crash_safety` fixture and `halfwrite.check_crash_safety` take the same arguments. Every function receives the test directory as a `pathlib.Path`. It is a different directory for each state, so do not keep absolute paths from an earlier call.

| Argument | Meaning |
| --- | --- |
| `run(root)` | The code under test. Runs once. |
| `check(root)` | Must hold after a crash at **any** moment. Typically: the old or the new data can be read. Fails by raising an exception or returning `False`. |
| `setup(root)` | Optional. Creates the files that exist, safely on disk, before `run`. |
| `recover(root)` | Optional. What your application does when it starts again after a crash, such as replaying a journal. Runs before every check, and is crashed too. See below. |
| `check_done(root)` | Optional. Must also hold for a crash **after** `run` returned. Typically: the new data is there. |
| `models` | `("kill", "power")` by default. `kill`: the process dies. `power`: the machine dies, and unsynced data may be lost, torn or zeroed. |
| `max_states` | Limit on the number of distinct states, 2000 by default. |

`check` may change files: call your real loading code there. If that code repairs something, pass it as `recover` instead, so that the repair is tested as well.

The functions must be ordinary functions. For async code, call `asyncio.run(...)` inside them. An `async def` or a generator is `InconclusiveError`, because its body would never run.

### Crashes during recovery

Code that uses a journal, or that finishes a half-done save at startup, can be interrupted a second time. Pass that code as `recover`:

```python
def test_recovery_survives_a_crash(crash_safety):
    crash_safety(
        setup=lambda root: store.save(root, "old"),
        run=lambda root: store.save(root, "new"),
        recover=lambda root: store.recover(root),
        check=lambda root: store.load(root) in ("old", "new"),
    )
```

halfwrite runs `recover` on every state that a crash of `run` can leave, and then `check`. After that it crashes `recover` at every step, runs it again on what is left, and checks again. This finds repairs that are not repeatable, that delete the journal too early, or that forget to sync:

```
a power loss during recovery breaks the check

   1  create  wal.tmp
   2  write   wal.tmp  100 bytes at 0
   3  fsync   wal.tmp
   4  rename  wal.tmp -> wal
 >>> power loss
recover starts
   5  create  data.tmp
   6  write   data.tmp  100 bytes at 0            LOST: not synced before the crash
   7  rename  data.tmp -> data
   8  unlink  wal
 >>> power loss

files after the second restart:
   data  0 bytes (before: 3 bytes)
```

`recover` must work without a crash too, because every application start calls it. If it raises an exception, the state counts as broken. Two crashes are tested, not three.

### Three results, not two

- **Pass**: every state was checked. The returned report says how many.
- **`CrashSafetyError`**: a state broke the check. The report shows the simplest one, or the first one found if there are too many states to check all of them. Its files are kept so you can look at them.
- **`InconclusiveError`**: halfwrite cannot tell, so the test does not pass. This happens when files were changed in a way it cannot follow (`sqlite3`, C extensions, `ctypes`, subprocesses, `mmap`), or when there are too many states. Every recording ends with a comparison of the recorded operations with the real directory, so changes made behind its back are noticed if they leave a trace. A C extension that changes a file and restores it before `run` returns is not.

### Links

`os.link` and `os.symlink` are followed, so you can test code that keeps a backup as a hard link, publishes a file with `os.link` so that it never overwrites another one, or switches a `current` symlink to a new version. Two limits keep every state independent of its directory; anything else is an `InconclusiveError`:

- A symlink needs a relative target without `..`, such as `v2` or `versions/v2`.
- All hard links of a file must be inside the test directory.

On Windows, symlinks need the developer mode or administrator rights.

### numpy and other native code

`numpy.save(path, array)` writes the file in C, where halfwrite cannot see it. Write to memory first:

```python
buffer = io.BytesIO()
numpy.save(buffer, array)
path.write_bytes(buffer.getbuffer())
```

`numpy.savez`, `pickle`, `json`, `zipfile` and `DataFrame.to_csv` work as they are.

### Threads and asyncio

Files may be saved from worker threads: `threading.Thread`, `ThreadPoolExecutor`, `asyncio.to_thread`. Two rules:

- **Everything must be finished when `run` returns.** Join threads and shut executors down inside `run` (`with ThreadPoolExecutor() as pool:`; `asyncio.run` does it for you). A thread that is still alive could write later, so the result is an `InconclusiveError`. This also applies to a global executor whose idle workers have touched the files. A task that you handed to such an executor and that has not touched a file yet is invisible to halfwrite: wait for its result inside `run`.
- **A test does not start while an earlier one is still busy.** If a test fails or times out and leaves a thread in the middle of a file operation, the next test waits up to a second for that operation and is otherwise inconclusive; the message names the thread. This includes a background thread that blocks in `os.read` on a pipe. A leftover thread that is between two operations when the next test starts cannot be recognised, so join your threads in a `finally`.
- **Only the order that happened is tested.** Your threads run once, and halfwrite tests crashes in the order of file operations it observed. It does not search for other interleavings, so a pass says nothing about race conditions. The report mentions it if more than one thread was involved.

### Too many states

If you get a `StateLimitError`, save less data in the test. The number of states grows with the number of unsynced writes: Python writes a large file in many blocks. The worst cases, in which everything that was not synced is lost, are checked first, so broken code is usually found even when the limit is reached.

## What a pass means

It means that no state **of the documented model** breaks your check. The model is deliberately small and precise: metadata operations persist in order, as on journaling filesystems, while unsynced file data may be missing, torn, zero-filled, or have one hole. It does not combine every imaginable reordering, and it trusts `fsync`. [docs/model.md](docs/model.md) has the exact rules and the limits.

Two platform notes:

- On Windows, Python cannot sync a directory. `check_done` therefore treats finished renames as durable there. Run your tests on Linux or macOS too if you need this guarantee.
- On macOS, `os.fsync` does not flush the drive's cache, `fcntl.fcntl(fd, fcntl.F_FULLFSYNC)` does. halfwrite counts both as a sync, so it does not tell you when the weaker one is not enough.

## How it is tested

- The state enumerator is compared with an independent brute-force implementation of the model on thousands of random operation sequences.
- The `kill` model is compared with reality: a real process is terminated after each operation, and the files it leaves must match.
- A set of known-broken and known-correct save functions must get the right verdict.

## Related tools

- [ALICE](https://github.com/madthanu/alice) and [wal-crash](https://github.com/ahmed-hashim-pro/wal-crash) trace whole programs with `strace` on Linux. Use them for databases and for code that is not Python.
- [CrashMonkey](https://github.com/utsaslab/crashmonkey) tests filesystems, [LazyFS](https://github.com/dsrhaslab/lazyfs) is a FUSE filesystem that drops unsynced data.
- [pytest-powercut](https://github.com/byabasaija/pytest-powercut) interrupts database transactions and HTTP calls between steps. It does not model what is on the disk.

## License

MIT
