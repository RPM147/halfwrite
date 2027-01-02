# The crash model

This document defines exactly which disk states halfwrite tests. The implementation and an independent brute-force enumerator in the test suite are both written from it.

## Recording

`run(root)` is executed once, for real, in a temporary directory. Every change it makes below `root` becomes one operation. Operations are numbered from 1 to N. The state left by `setup(root)` is assumed to be fully durable.

| Kind | Operations |
| --- | --- |
| data (belong to one file) | `Write`, `Truncate` |
| metadata (change directory entries) | `Link` (create a file or directory), `HardLink` (give a file another name), `Symlink` (create a symbolic link), `Unlink` (remove a file or directory), `Rename` |
| barriers | `SyncFile`, `SyncDir`, `SyncAll` |

`run` may use several threads. Each operation and its record are one indivisible step, so the numbering is the order in which the operations really took effect. Only this observed order is examined, not other orders in which the threads could have run. All threads that `run` started or that changed files must have finished when it returns, otherwise the result is inconclusive.

Data that is still in a Python buffer has not reached the operating system, so it is not an operation until it is flushed.

### Links

Data belongs to the file, not to its name: all hard links of a file show the same content in every state, and syncing the file through one name makes the data durable for all. Removing one name leaves the others. Renaming one name of a file over another one does nothing on POSIX systems and removes the source on Windows; what really happened is recorded.

A symbolic link is a directory entry with a target that never changes, and both become durable together. Renaming or removing it does not affect its target. Only relative targets without `..` are supported. They cannot leave `root`, so a state means the same in every directory.

On Windows, a path is also resolved when it leads into the recording root from outside, through a symbolic link or junction. A path that Windows and Python could read differently is inconclusive: stored names that end in a dot or space or are device names such as `NUL`, `..` in a `\\?\` path, and dangling links whose target starts with a single backslash. Links with unusual targets that only low-level system calls can create are not tested systematically.

## Model `kill`: the process dies, the system survives

For every crash point k from 0 to N: operations 1 to k took effect, the rest never happened. The operating system still holds everything that was handed to it, so nothing is lost or reordered.

## Model `power`: the machine dies

For every crash point k from 0 to N, a state is any combination of one metadata outcome and one data outcome for each file.

### Metadata outcome

Metadata operations persist **in order**, as they do on journaling filesystems (ext4, XFS, NTFS, APFS). The outcome is a prefix of the metadata operations among 1..k. The prefix must contain:

- every metadata operation that precedes a `SyncAll` that is among 1..k;
- every metadata operation that changed directory D and precedes a `SyncDir(D)` that is among 1..k, and therefore also everything before it. A rename changes both its source and its destination directory. Either directory's sync makes it durable.

Syncing a file does **not** make its directory entry durable.

### Data outcome

Take a file. Its data operations that precede a `SyncFile` of that file, or a `SyncAll`, among 1..k are durable. The remaining ones among 1..k are pending: p1 ... pn. The content is the durable content followed by one of:

1. **prefix**: p1..pj applied, for j from 0 to n;
2. **torn**: p1..p(j-1) applied, then only the first c bytes of the write pj, for j from 1 to n;
3. **size only**: p1..pj reached the disk as metadata but not as data, for j from 1 to n: a write only extends the file with zero bytes to the end of its range if the file was shorter, and a truncate is applied normally;
4. **hole**: all of p1..pn applied except pj, for j from 1 to n-1.

The cut points c of a write with `length` bytes at `offset` are `length // 2` and the largest c for which `offset + c` is a multiple of 4096, each only if 0 < c < length.

A write beyond the end of the file fills the gap with zero bytes. A truncate to a larger size extends with zero bytes.

On a case-insensitive filesystem, a rename that replaces an entry with a different spelling removes the old spelling in the same atomic step.

Data and metadata are not ordered relative to each other. That is why a rename can survive while the data of the renamed file does not.

### After `run` returned

The states with k = N are also the states of a crash *after* `run` returned. `check_done` runs on them. Python offers no way to sync a directory on Windows, so there the metadata outcome for the `check_done` states contains all metadata operations. The other states still include lost metadata at k = N, without `check_done`.

## Recovery: a second crash

If `recover(root)` is given, every state is judged by running `recover` in it and then the check, `check_done` in a fresh copy with its own `recover`. An exception from `recover` breaks the state.

`recover` is recorded like `run`, and the states after one more crash are judged in the same way. Here `recover` runs again and is not crashed a third time. What is durable when `recover` starts depends on the first crash:

- **After a power loss** the restart state is what is on the disk, so all of it is durable. This includes the states in which the power loss destroyed nothing. The second crash follows the rules above with that state as the initial one and the operations of `recover`.
- **After a process kill at k** the operations 1..k are still in the memory of the operating system. The second crash follows the rules above for the sequence "operations 1..k of `run`, then the operations of `recover`", with crash points from k on. A power loss can now destroy data that `run` never synced, although `recover` has read it.

`models` applies to both crashes.

`check_done` also runs on the states after the second crash if the first crash came after `run` returned and the first state is one of those for which `check_done` runs. On Windows, metadata operations of `run` count as durable there as described above; those of `recover` may be lost.

`recover` is recorded once for each distinct state. If it behaves differently each time, only the observed behaviour is tested.

## Distinct states

Two states are the same if the directory trees reachable from `root` are equal: same paths, same kinds, same contents, the same link targets, and the same names belonging to one file. Each distinct state is checked once, reported with the fewest lost operations that produce it, then the earliest crash point.

`max_states` covers the states after both crashes together. If there are more distinct states than `max_states` and none of those examined fails, the result is *inconclusive*, never a pass. To make the examined ones count, the states without losses come first, then those in which all pending operations of every file, or of one file, are lost or persisted as size only, then all others. A failure found in this case is the first one in that order, not necessarily the simplest one.

## What the model does not cover

- **Not every possible reordering.** Several independent holes in one file are not combined, and a write is torn at two points at most. Finding no failure is strong evidence, not a proof.
- **Hardware that lies.** `fsync` is assumed to work. On macOS `os.fsync` does not flush the drive cache; `fcntl.F_FULLFSYNC` does.
- **Other thread interleavings** than the one observed.
- Permissions, timestamps and extended attributes.
- Filesystems without metadata ordering, such as FAT and ext2.
- A third crash, while recovering from the second.
