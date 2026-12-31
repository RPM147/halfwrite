"""Render a reproducible crash witness without running the check again."""

from __future__ import annotations

from pathlib import Path

from ._model import CrashState, apply_ops
from ._ops import Link, Op, Recording, Rename, SyncDir, SyncFile, Tree, Truncate, Unlink, Write


def plain(text: str) -> str:
    return "".join(c if " " <= c <= "~" else ascii(c)[1:-1] for c in text)


def describe_error(error: Exception) -> str:
    try:
        message = plain(str(error))
    except Exception:
        message = "<unprintable exception>"
    return f"{plain(type(error).__name__)}: {message}"


def _describe(op: Op) -> str:
    path = op.path or getattr(op, "name", "") or f"node {getattr(op, 'node', '?')}"
    if isinstance(op, Link):
        return f"{'mkdir' if op.is_dir else 'create':8}{path}"
    if isinstance(op, Rename):
        return f"rename  {op.path or op.src_name} -> {op.dst_path or op.dst_name}"
    if isinstance(op, Unlink):
        return f"unlink  {path}"
    if isinstance(op, Write):
        return f"write   {path}  {len(op.data)} bytes at {op.offset}"
    if isinstance(op, Truncate):
        return f"truncate {path} to {op.size} bytes"
    if isinstance(op, SyncFile):
        return f"fsync   {path}"
    if isinstance(op, SyncDir):
        return f"syncdir {op.path or '.'}"
    return "sync all"


def _hint(recording: Recording, state: CrashState, initial: Tree, done_check: bool) -> str:
    ops = recording.ops[: state.crash_after]
    if state.model == "kill" and ops:
        last = ops[-1]
        if isinstance(last, Truncate) and last.size == 0 and initial.get(last.path):
            return "write to a temp file and use os.replace instead of truncating in place"
    if done_check and any(isinstance(ops[i - 1], Link | Unlink | Rename) for i in state.lost):
        return "sync the directory after changing its entries"

    # Match the renamed node, since the same path may have been reused.
    dirs = {node: entries.copy() for node, entries in recording.dirs.items()}
    writes: set[int] = set()
    for i, op in enumerate(ops, 1):
        if isinstance(op, Write) and i in state.lost:
            writes.add(op.node)
        elif isinstance(op, Link):
            dirs[op.parent][op.name] = op.node
            if op.is_dir:
                dirs[op.node] = {}
        elif isinstance(op, Unlink):
            del dirs[op.parent][op.name]
        elif isinstance(op, Rename):
            node = dirs[op.src_parent].pop(op.src_name)
            if op.replaced:
                del dirs[op.dst_parent][op.replaced]
            dirs[op.dst_parent][op.dst_name] = node
            if i not in state.lost and node in writes:
                return f"sync {op.path or op.src_name} (flush, then os.fsync) before renaming it"
    return ""


def _files(tree: Tree, initial: Tree) -> list[str]:
    lines = []
    for path in sorted(tree.keys() | initial.keys()):
        if path not in tree:
            detail = "missing"
        elif (data := tree[path]) is None:
            detail = "directory"
        else:
            detail = f"{len(data)} bytes"
        before = initial.get(path)
        if before is not None and before != tree.get(path):
            detail += f" (before: {len(before)} bytes)"
        content = tree.get(path)
        if content and content != before and len(content) <= 64:
            preview = repr(content[:24])
            detail += "  " + preview + ("..." if len(content) > 24 else "")
        lines.append(f"   {plain(path)}  {detail}")
    return lines or ["   (empty)"]


def failure_report(
    recording: Recording, state: CrashState, directory: Path, error: Exception, done_check: bool
) -> str:
    k, n = state.crash_after, len(recording.ops)
    event = "power loss" if state.model == "power" else "process kill"
    name = "check_done" if done_check else "check"
    lines = [f"a {event} after step {k} of {n} breaks the {name}", ""]
    if recording.threads > 1:
        lines.insert(1, f"operations of {recording.threads} threads, in the observed order")
    relevant = sorted(state.lost)
    show = set(range(k - 4, k + 3)) | {1, 2}
    for i in relevant[:4] + relevant[-4:]:
        show.update((i - 1, i, i + 1))
    if not k:
        lines.append(f" >>> {event}")
    omitted = False
    for i, op in enumerate(recording.ops, 1):
        if n > 18 and i not in show:
            if not omitted:
                lines.append("      ... (not executed)" if i > k else "      ...")
            omitted = True
            continue
        omitted = False
        line = f"{i:4}  {plain(_describe(op))}"
        if i > k:
            line += "  (not executed)"
        elif i in state.lost:
            reason = state.lost[i]
            if reason == "lost":
                reason = "not synced before the crash"
            line = f"{line:<48}  LOST: {reason}"
        lines.append(line)
        if i == k:
            lines.append(f" >>> {event}")

    initial = apply_ops(recording, 0)
    lines.extend(["", "files after the restart:", *_files(state.tree, initial), ""])
    lines.append(f"{name} failed: {describe_error(error)}")
    hint = _hint(recording, state, initial, done_check)
    if hint:
        lines.append(f"hint: {plain(hint)}")
    lines.append(f"state kept in: {plain(str(directory))}")
    return "\n".join(lines)
