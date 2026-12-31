"""Run the two-save demonstration with python -m halfwrite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import CrashSafetyError, check_crash_safety


def _setup(root: Path) -> None:
    (root / "config.json").write_bytes(b'{"mode":"old"}')


def _save(root: Path, *, sync: bool) -> None:
    temp = root / "config.json.tmp"
    with temp.open("wb") as stream:
        stream.write(b'{"mode":"updated"}')
        if sync:
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(temp, root / "config.json")


def _check(root: Path) -> bool:
    config = json.loads((root / "config.json").read_bytes())
    return config in ({"mode": "old"}, {"mode": "updated"})


def main() -> int:
    with TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        print("1. Temp file and rename without fsync")
        try:
            check_crash_safety(lambda root: _save(root, sync=False), _check, setup=_setup, workdir=workdir)
        except CrashSafetyError as exc:
            print(exc)
            state = vars(exc)["state"]
            if state.model != "power" or state.tree.get("config.json") != b"":
                print("Expected a power loss leaving an empty config.json.")
                return 1
        else:
            print("Expected a crash failure.")
            return 1

        print("\n2. Flush and fsync before rename")
        print(check_crash_safety(lambda root: _save(root, sync=True), _check, setup=_setup, workdir=workdir))
        print("Demo files will be removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
