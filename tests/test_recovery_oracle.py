"""Two crashes, compared with a brute-force reading of docs/model.md.

The expected states come from real recordings of "run up to step k, then recover", so nothing here
knows how halfwrite joins the two. Like test_model_oracle, this file shares no code with the
implementation apart from the recorder.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_model_oracle import contents, directories_after, durable_metadata, is_metadata, persist_all, trees

from halfwrite import CrashSafetyError, check_crash_safety
from halfwrite._ops import Truncate, Write
from halfwrite._recorder import record

NT = os.name == "nt"
NAMES = ["a", "b", "d/a"]


def step(root, action):
    """Exactly one recorded operation, or nothing if it is impossible."""
    kind, name, *more = action
    path = root / name
    if kind == "create":
        if path.parent.is_dir() and not path.exists():
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR))
    elif kind == "mkdir":
        if not path.exists():
            path.mkdir()
    elif kind == "rename":
        target = root / more[0]
        if path.is_file() and target.parent.is_dir() and name != more[0]:
            os.replace(path, target)
    elif kind == "syncdir":
        if not NT and path.is_dir():
            fd = os.open(path, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
    elif path.is_file():
        if kind == "unlink":
            path.unlink()
            return
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
        try:
            if kind == "fsync":
                os.fsync(fd)
            elif kind == "truncate":
                os.ftruncate(fd, more[0])
            else:
                os.lseek(fd, 0, os.SEEK_END if more[0] is None else os.SEEK_SET)
                os.write(fd, more[1])
        finally:
            os.close(fd)


INITIAL = [(), (("a", b"old"),), (("a", b"old"), ("b", b"new")), (("d", None), ("d/a", b"q"))]


@st.composite
def programs(draw):
    """Steps that mostly do something when they run in order: (initial tree, run, recover)."""
    initial = draw(st.sampled_from(INITIAL))
    files = {name for name, data in initial if data is not None}
    folder = ("d", None) in initial

    def steps(count):
        nonlocal folder
        for _ in range(count):
            kinds = ["create", "create"] if len(files) < 2 else []
            kinds += ["write"] * 4 + ["fsync", "rename", "rename", "unlink", "truncate"] if files else []
            kinds += ["syncdir"] if folder else ["syncdir", "mkdir"]
            kind = draw(st.sampled_from(kinds))
            usable = NAMES if folder else NAMES[:2]
            name = draw(st.sampled_from(sorted(files) if files else usable))
            if kind == "create":
                name = draw(st.sampled_from(usable))
                files.add(name)
                yield kind, name
            elif kind == "write":
                yield kind, name, draw(st.sampled_from([0, None])), draw(st.sampled_from([b"X", b"yz"]))
            elif kind == "truncate":
                yield kind, name, draw(st.sampled_from([0, 1, 4]))
            elif kind == "rename":
                target = draw(st.sampled_from([x for x in usable if x != name]))
                files.discard(name)
                files.add(target)
                yield kind, name, target
            elif kind == "mkdir":
                folder = True
                yield kind, "d"
            elif kind == "syncdir":
                yield kind, draw(st.sampled_from([".", "d"]))
            else:
                if kind == "unlink":
                    files.discard(name)
                yield kind, name

    run = list(steps(draw(st.integers(1, 5))))
    guards = st.sampled_from([None, *NAMES[:2]])
    recover = [(action, draw(guards)) for action in steps(draw(st.integers(1, 4)))]
    return initial, run, recover


def intact(path):
    data = path.read_bytes() if path.is_file() else b""
    return data != b"" and b"\0" not in data


def snapshot(root):
    return frozenset(
        (p.relative_to(root).as_posix(), None if p.is_dir() else p.read_bytes()) for p in root.rglob("*")
    )


def crashes(rec, models, first, done_from):
    """(all trees, done trees) of a crash after at least `first` operations."""
    everything, done = set(), set()
    for k in range(first, len(rec.ops) + 1):
        ops = rec.ops[:k]
        meta = [op for op in ops if is_metadata(op)]
        needed = 0 if done_from is None or not NT else sum(map(is_metadata, rec.ops[:done_from]))

        def exact(node, ops=ops):
            own = [op for op in ops if isinstance(op, Write | Truncate) and op.node == node]
            return {persist_all(rec.files.get(node, b""), own)}

        def lossy(node, ops=ops):
            return contents(rec, node, ops)

        outcomes = [(len(meta), exact)] if "kill" in models else []
        if "power" in models:
            outcomes += [(m, lossy) for m in range(durable_metadata(ops), len(meta) + 1)]
        for m, variants in outcomes:
            found = set(trees(directories_after(rec, meta[:m]), variants))
            everything |= found
            if done_from is not None and k >= done_from and m >= needed:
                done |= found
    return everything, done


def expected(tmp, initial, run, recover, models):
    def observe(tree, *functions):
        root = Path(tempfile.mkdtemp(dir=tmp))
        for name, data in sorted(tree):
            (root / name).mkdir() if data is None else (root / name).write_bytes(data)
        rec = record(root, lambda r: [f(r) for f in functions])
        shutil.rmtree(root)
        return rec

    def first_steps(k):
        return lambda root: [step(root, action) for action in run[:k]]

    whole = observe(initial, first_steps(len(run)))
    n = len(whole.ops)
    checked, done = crashes(whole, models, 0, n)
    if "power" in models:
        power, power_done = crashes(whole, ("power",), 0, n)
        for tree in power:
            found, _ = crashes(observe(tree, recover), models, 0, None)
            checked |= found
            if tree in power_done:
                done |= found
    if "kill" in models:
        seen = set()
        for i in range(len(run) + 1):
            k = len(observe(initial, first_steps(i)).ops)
            if k in seen:
                continue
            seen.add(k)
            both = observe(initial, first_steps(i), recover)
            found, found_done = crashes(both, models, k, n if k == n else None)
            checked |= found
            done |= found_done
        assert seen == set(range(n + 1)), "every step is one operation"
    return checked, done, n


def observed(tmp, initial, run, recover, models):
    """The trees on which halfwrite started recover, followed by check and by check_done."""
    checked, done, current = set(), set(), None

    def setup(root):
        for name, data in sorted(initial):
            (root / name).mkdir() if data is None else (root / name).write_bytes(data)

    def start(root):
        nonlocal current
        current = snapshot(root)
        recover(root)

    check_crash_safety(
        lambda root: [step(root, action) for action in run] and None,
        lambda root: checked.add(current),
        check_done=lambda root: done.add(current),
        recover=start,
        setup=setup,
        models=models,
        max_states=10**6,
        workdir=tmp,
    )
    return checked, done


@pytest.mark.parametrize("models", [("kill", "power"), ("power",), ("kill",)], ids="-".join)
@settings(max_examples=40, deadline=None)
@given(program=programs())
def test_every_pair_of_crashes_is_judged(tmp_path_factory, models, program):
    initial, run, recover = program

    def restart(root):
        for action, guard in recover:
            # Different states take different branches, as in real recovery code.
            if guard is None or intact(root / guard):
                step(root, action)

    tmp = tmp_path_factory.mktemp("two")
    try:
        want_checked, want_done, n = expected(tmp, initial, run, restart, models)
        if n:
            got_checked, got_done = observed(tmp, initial, run, restart, models)
            assert got_checked == want_checked
            assert got_done == want_done
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_hint_to_sync_a_directory_appears_only_where_that_is_possible(tmp_path):
    def recover(root):
        if (root / "wal").exists() and (root / "wal").read_bytes() == b"new":
            (root / "done").touch()
            with open(root / "wal", "r+b") as wal:
                wal.truncate(0)

    def run(root):
        with open(root / "wal", "r+b", buffering=0) as wal:
            wal.write(b"new")
            os.fsync(wal.fileno())

    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(
            run,
            lambda root: True,
            setup=lambda root: (root / "wal").write_bytes(b"old"),
            recover=recover,
            check_done=lambda root: (root / "done").exists(),
            workdir=tmp_path,
        )
    assert "create  done" in str(caught.value)
    assert ("sync the directory" in str(caught.value)) == (not NT)
