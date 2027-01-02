"""Many threads at once, compared with reality after every single operation."""

from __future__ import annotations

import asyncio
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from halfwrite import CrashSafetyError, check_crash_safety
from halfwrite._model import apply_ops
from halfwrite._ops import Rename, SyncFile, Write
from halfwrite._recorder import record
from halfwrite._recorder_tree import initial, snapshot


def record_and_compare(root, run):
    """Record run. Whenever an operation is recorded, the real directory must equal its replay."""
    start, _ = initial(snapshot(root, []))
    ops, wrong = [], []

    def on_op(k, op):
        ops.append(op)
        assert len(ops) == k
        expected = apply_ops(replace(start, ops=tuple(ops)), k)
        actual = snapshot(root, [])
        if actual != expected:
            wrong.append((k, op))

    result = record(root, run, on_op=on_op)
    assert not wrong
    assert list(result.ops) == ops
    return result


def in_threads(count, work):
    """Start all threads at the same moment and pass on their exceptions."""
    barrier = threading.Barrier(count)

    def start(i):
        barrier.wait(20)
        work(i)

    with ThreadPoolExecutor(count) as pool:
        for future in [pool.submit(start, i) for i in range(count)]:
            future.result(60)


def private_files(root, i, rng):
    """Every thread works on its own names, in shared directories."""
    for n in range(4):
        tmp, final = root / f"{i}.tmp", root / f"{i}-{rng.randrange(2)}"
        with open(tmp, "wb") as f:
            f.write(bytes([65 + i]) * rng.randrange(1, 40))
            if rng.random() < 0.5:
                f.flush()
                os.fsync(f.fileno())
            f.write(b"tail")
        choice = rng.randrange(4)
        if choice == 0:
            os.replace(tmp, final)
        elif choice == 1:
            os.remove(tmp)
        elif choice == 2:
            (root / f"d{i}-{n}").mkdir()
            os.replace(tmp, root / f"d{i}-{n}" / "x")
        else:
            os.truncate(tmp, rng.randrange(8))


@pytest.mark.parametrize("seed", range(6))
def test_every_prefix_is_real(tmp_path, seed):
    (tmp_path / "0-0").write_bytes(b"before")

    def run(root):
        in_threads(5, lambda i: private_files(root, i, random.Random(seed * 100 + i)))

    result = record_and_compare(tmp_path, run)
    assert result.threads == 5


@pytest.mark.parametrize("buffering", [0, -1])
def test_one_shared_file_object(tmp_path, buffering):
    """Writes, seeks and reads of the same descriptor compete. The recorded offsets must be the real ones."""

    def run(root):
        with open(root / "f", "w+b", buffering=buffering) as f:
            def work(i):
                rng = random.Random(i)
                for _ in range(25):
                    choice = rng.randrange(5)
                    if choice < 3:
                        f.write(bytes([65 + i]) * rng.randrange(1, 6))
                    elif choice == 3:
                        f.seek(rng.randrange(30))
                    else:
                        f.read(rng.randrange(1, 9))
                    if buffering:
                        f.flush()

            in_threads(4, work)

    result = record_and_compare(tmp_path, run)
    assert any(isinstance(op, Write) for op in result.ops)


def test_one_shared_descriptor(tmp_path):
    def run(root):
        fd = os.open(root / "f", os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0))
        copy = os.dup(fd)

        def work(i):
            rng = random.Random(i)
            for _ in range(25):
                target = rng.choice((fd, copy))
                choice = rng.randrange(4)
                if choice < 2:
                    os.write(target, bytes([65 + i]) * rng.randrange(1, 6))
                elif choice == 2:
                    os.lseek(target, rng.randrange(30), os.SEEK_SET)
                else:
                    os.read(target, rng.randrange(1, 9))

        in_threads(4, work)
        os.close(copy)
        os.close(fd)

    record_and_compare(tmp_path, run)


def test_descriptor_numbers_are_reused_between_threads(tmp_path):
    """Files outside and inside the root are opened and closed all the time and swap numbers."""
    root, outside = tmp_path / "in", tmp_path / "out"
    root.mkdir()
    outside.mkdir()

    def run(root):
        def work(i):
            for n in range(40):
                place = root if (i + n) % 2 else outside
                fd = os.open(place / f"{i}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
                os.write(fd, b"%d-%d" % (i, n))
                os.close(fd)

        in_threads(6, work)

    result = record_and_compare(root, run)
    assert not any(b"-" not in op.data for op in result.ops if isinstance(op, Write))


# Verdicts of real saves

OLD, NEW = {"v": "old"}, {"v": "new"}


def setup(root):
    (root / "c").write_text(json.dumps(OLD))


def check(root):
    return json.loads((root / "c").read_text()) in (OLD, NEW)


def write(root, sync):
    with open(root / "t", "w") as f:
        json.dump(NEW, f)
        if sync:
            f.flush()
            os.fsync(f.fileno())


def save(root, sync):
    write(root, sync)
    os.replace(root / "t", root / "c")


def with_to_thread(root, sync):
    asyncio.run(asyncio.to_thread(save, root, sync))


def with_pool(root, sync):
    with ThreadPoolExecutor(2) as pool:
        pool.submit(write, root, sync).result(20)
        pool.submit(os.replace, root / "t", root / "c").result(20)


def with_thread(root, sync):
    worker = threading.Thread(target=save, args=(root, sync))
    worker.start()
    worker.join(20)


def split_between_threads(root, sync):
    """The worker writes, the main thread publishes."""
    worker = threading.Thread(target=write, args=(root, sync))
    worker.start()
    worker.join(20)
    os.replace(root / "t", root / "c")


@pytest.mark.parametrize("how", [with_to_thread, with_pool, with_thread, split_between_threads])
def test_verdicts(how, tmp_path):
    report = check_crash_safety(lambda r: how(r, True), check, setup=setup, workdir=tmp_path)
    assert report.states > 3
    with pytest.raises(CrashSafetyError) as caught:
        check_crash_safety(lambda r: how(r, False), check, setup=setup, workdir=tmp_path)
    assert caught.value.state.model == "power"


def test_a_sync_in_another_thread_that_comes_too_late(tmp_path):
    """The file is published first and synced later by another thread."""

    def run(root):
        published = threading.Event()

        def late():
            assert published.wait(20)
            fd = os.open(root / "c", os.O_RDWR)
            os.fsync(fd)
            os.close(fd)

        worker = threading.Thread(target=late)
        worker.start()
        save(root, False)
        published.set()
        worker.join(20)

    with pytest.raises(CrashSafetyError):
        check_crash_safety(run, check, setup=setup, workdir=tmp_path)
    kinds = [type(op) for op in record_and_compare_in(tmp_path / "again", run).ops]
    assert kinds.index(Rename) < kinds.index(SyncFile)


def record_and_compare_in(root, run):
    root.mkdir()
    setup(root)
    return record_and_compare(root, run)


def test_several_busy_background_threads_do_not_hold_off_a_recording(tmp_path):
    """Their calls overlap all the time, so waiting for one quiet moment by chance is not enough."""
    captured, stop = [], threading.Event()
    (tmp_path / "first").mkdir()
    record(tmp_path / "first", lambda _: captured.append(os.lseek))
    with open(tmp_path / "other", "wb", buffering=0) as other:

        def spin():
            while not stop.is_set():
                captured[0](other.fileno(), 0, os.SEEK_SET)

        threads = [threading.Thread(target=spin, daemon=True) for _ in range(6)]
        for thread in threads:
            thread.start()
        try:
            for i in range(10):
                root = tmp_path / f"r{i}"
                root.mkdir()
                record(root, lambda r: (r / "f").write_bytes(b"ok"))
        finally:
            stop.set()
            for thread in threads:
                thread.join()


def test_open_warnings_point_at_the_caller(tmp_path):
    def run(root):
        with pytest.warns(RuntimeWarning, match="line buffering") as caught:
            open(root / "f", "wb", buffering=1).close()
        assert caught[0].filename == __file__

    record(tmp_path, run)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_can_record_while_the_parent_has_a_call_in_flight(tmp_path):
    captured, entered, release = [], threading.Event(), threading.Event()
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    record(tmp_path / "first", lambda _: captured.append(os.open))

    class Name:
        def __fspath__(self):
            entered.set()
            release.wait(20)
            return os.devnull

    thread = threading.Thread(target=lambda: os.close(captured[0](Name(), os.O_RDONLY)))
    thread.start()
    assert entered.wait(5)
    try:
        child = os.fork()
        if not child:
            code = 1
            try:
                record(tmp_path / "second", lambda r: (r / "f").write_bytes(b"ok"))
                code = 0
            finally:
                os._exit(code)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    finally:
        release.set()
        thread.join()
