"""Where does Windows really create a file, and does halfwrite know?

Random symlinks, junctions, short names and verbatim paths. A path may be refused, but never
resolved to a place where the file is not.
"""

from __future__ import annotations

import os
import random
import shutil
import sys

import pytest

from halfwrite._recorder import _stored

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
            _winapi.CreateJunction(base + rng.choice(folders), base + link)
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
