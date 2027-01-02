"""Where do Windows file operations really land, and does halfwrite know?

Random symlinks, junctions, short names and verbatim paths. A path may be refused, but never
resolved to a place where the file is not, and no change below the root may go unnoticed.
"""

from __future__ import annotations

import os
import random
import shutil
import sys

import pytest

from halfwrite import InconclusiveError, _recorder
from halfwrite._recorder import _stored, record

if sys.platform != "win32":
    pytest.skip("Windows path rules", allow_module_level=True)

import _winapi
import ctypes

VERBATIM = "\\\\?\\"
NAMES = ["a", "b", "Long Folder Name"] * 3 + ["d.", "e ", "NUL", "x" * 120]
LINKS = ["l", "m", "k.", "Long Link Name"]
TARGETS = ["new", "l", "m", "k.", "a", "a\\new", "b\\l", "d.\\new"]


def short(path):
    buffer = ctypes.create_unicode_buffer(32768)
    return buffer.value if ctypes.windll.kernel32.GetShortPathNameW(path, buffer, 32768) else path


def files(base):
    """All files below base, without following any link."""
    found = set()
    for entry in os.scandir(base):
        if entry.stat(follow_symlinks=False).st_file_attributes & 0x400:
            continue
        found |= files(entry.path) if entry.is_dir(follow_symlinks=False) else {entry.path}
    return found


def layout(rng, base):
    """Random directories and links. Returns the links."""
    folders, links = [""], []
    for _ in range(rng.randint(2, 5)):
        folder = rng.choice(folders) + "\\" + rng.choice(NAMES)
        if not os.path.lexists(base + folder):
            os.mkdir(base + folder)
            folders.append(folder)
    for _ in range(rng.randint(1, 5)):
        folder = rng.choice(folders)
        link = folder + "\\" + rng.choice(LINKS)
        inside = rng.choice(folders) + rng.choice(["", "\\new", "\\new\\f", "\\l", "\\m"])
        kind = rng.choice(["relative", "relative", "absolute", "verbatim", "up", "junction"])
        if os.path.lexists(base + link):
            continue
        if kind == "junction":
            target = base.removeprefix(VERBATIM) + rng.choice(folders)
            if not os.path.isdir(target):  # CreateJunction takes no verbatim target, so no "d." or "e "
                continue
            _winapi.CreateJunction(target, base + link)
        else:
            target = {
                "relative": rng.choice(TARGETS),
                "absolute": base.removeprefix(VERBATIM) + inside,
                "verbatim": base + inside,
                "up": "..\\" * max(1, folder.count("\\")) + (inside.lstrip("\\") or "new"),
            }[kind]
            os.symlink(target, base + link, target_is_directory=rng.random() < 0.5)
        links.append(link)
    return links


def spelling(rng, base, links):
    path = rng.choice(links) + rng.choice(["", "", "\\new", "\\l", "\\m", "\\a\\new", "\\..\\new"])
    plain = base.removeprefix(VERBATIM) + path
    form = rng.choice(["plain", "verbatim", "short"])
    if form == "short":
        return short(os.path.dirname(plain)) + "\\" + os.path.basename(plain)
    return VERBATIM + plain if form == "verbatim" else plain


@pytest.mark.parametrize("seed", range(4))
def test_a_new_file_is_where_halfwrite_expects_it(tmp_path, seed):
    try:
        os.symlink("x", tmp_path / "probe")
    except OSError:
        pytest.skip("symlink privilege unavailable")
    rng = random.Random(seed)
    right = refused = 0
    for i in range(80):
        # A link to base followed by ".." leads to the directory above it.
        above = VERBATIM + os.path.realpath(tmp_path) + f"\\{i}"
        base = above + "\\base"
        os.makedirs(base)
        links = layout(rng, base)
        for _ in range(4 if links else 0):
            path = spelling(rng, base, links)
            try:
                expected = str(_stored(type(tmp_path)(path)))
            except (OSError, ValueError):
                expected = None
            before = files(above)
            try:
                os.close(os.open(path, os.O_CREAT | os.O_WRONLY))
            except OSError:
                continue
            new = files(above) - before
            if not new:
                assert os.path.abspath(path) == "\\\\.\\NUL", path  # written to the device
                continue
            (created,) = new
            os.unlink(created)
            if expected is None:
                refused += 1
                continue
            assert os.path.normcase(expected) == os.path.normcase(created.removeprefix(VERBATIM)), path
            right += 1
        shutil.rmtree(above)
    assert right > refused / 2 and right > 20


DOORS = ["l", "k.", "m ", "n..", "o. .", "Long Link Name"]
CALLS = ["open", "replace", "rename", "link", "unlink", "rmdir", "mkdir"]


def doors(rng, root, outside):
    """Links outside the root, most of them leading into it. Returns their paths."""
    folders = ["", "\\d.", "\\e ", "\\Long Folder Name"]
    for folder in folders[1:]:
        os.mkdir(VERBATIM + outside + folder)
    links = []
    for _ in range(rng.randint(1, 4)):
        link = rng.choice(folders) + "\\" + rng.choice(DOORS)
        target = rng.choice(
            [root, root, root + "\\a", root + "\\Long Name", outside + rng.choice(["", folders[3]])]
        )
        if os.path.lexists(VERBATIM + outside + link):
            continue
        if rng.random() < 0.6:
            _winapi.CreateJunction(target, VERBATIM + outside + link)
        else:
            prefix = rng.choice(["", VERBATIM])
            os.symlink(prefix + target, VERBATIM + outside + link, target_is_directory=True)
        links.append(outside + link)
    return links


def act(call, root, source, path):
    if call == "open":
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY))
    elif call in ("replace", "rename"):
        getattr(os, call)(source, path)
    elif call == "link":
        os.link(root + "\\file", path)
    else:
        getattr(os, call)(path)


def entries(root):
    return {
        os.path.join(d, name): os.lstat(os.path.join(d, name)).st_ino
        for d, folders, names in os.walk(VERBATIM + root)
        for name in folders + names
    }


@pytest.mark.parametrize("seed", range(4))
def test_no_change_below_the_root_goes_unnoticed(tmp_path, seed):
    try:
        os.symlink("x", tmp_path / "probe")
    except OSError:
        pytest.skip("symlink privilege unavailable")
    rng = random.Random(seed)
    recorded = dict.fromkeys(CALLS, 0)
    for i in range(60 * len(CALLS)):
        call = CALLS[i % len(CALLS)]
        top = os.path.realpath(tmp_path) + f"\\{i}"
        root, outside = top + "\\root", top + "\\outside"
        for folder in (root + "\\a\\empty", root + "\\Long Name", outside):
            os.makedirs(folder)
        for file in (root + "\\file", root + "\\a\\file", outside + "\\source"):
            with open(file, "wb") as f:
                f.write(b"data")
        names = ["new", "file", "FILE", "a\\new", "a\\file", "a\\empty", ".\\new", "new.", "file "]
        if call == "unlink":
            names = ["file", "FILE", "a\\file", "file ", "a\\.\\file."]
        if rng.random() < 0.2:
            names = ["new \\", "new..\\", "new/", "NUL", "NUL\\"]
        elif call == "rmdir":
            names = ["empty", "EMPTY.", "a\\empty", "a\\.\\empty "]
        path = rng.choice(doors(rng, root, outside)) + "\\" + rng.choice(names)
        form = rng.choice(["plain", "plain", "verbatim", "device", "short", "relative"])
        if form == "verbatim":
            path = VERBATIM + path
        elif form == "device":
            path = "\\\\.\\" + path
        elif form == "short":
            path = short(os.path.dirname(path)) + "\\" + os.path.basename(path)
        elif form == "relative" and os.path.splitdrive(path)[0] == os.path.splitdrive(os.getcwd())[0]:
            path = "..\\" * 40 + path[3:]
        source = rng.choice([root + "\\file", root + "\\file", outside + "\\source"])
        refused = []

        def run(_, call=call, root=root, source=source, path=path, refused=refused):
            before = entries(root)
            try:
                act(call, root, source, path)
            except OSError:
                pass
            recorder = _recorder._active
            refused += recorder.issues
            if entries(root) != before:
                assert recorder.ops or recorder.issues, (call, path)
                recorded[call] += not recorder.issues

        try:
            record(type(tmp_path)(root), run)
        except InconclusiveError:
            assert refused, (call, path)  # only a path that was refused, never a wrong one
        shutil.rmtree(VERBATIM + top)
    assert min(recorded.values()) > 3, recorded
