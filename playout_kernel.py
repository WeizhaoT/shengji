"""Compiles and loads the C versions of the playout rules (dh_playout.c, sj_playout.c).

Each file is compiled once with the system's C compiler (`cc`, or the one named by CC) into a cache folder. Without a
compiler, or with NO_PLAYOUT_KERNEL=1, `load` returns None and the callers use the same rule written in Python.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


def load(source_name: str) -> Optional[ctypes.CDLL]:
    if os.getenv("NO_PLAYOUT_KERNEL"):
        return None
    source = Path(__file__).with_name(source_name)
    try:
        key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        user = getattr(os, "getuid", int)()  # Windows has none; its temporary folder is private anyway
        folder = Path(tempfile.gettempdir()) / f"doublehearts-{user}"
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.stat().st_uid != user:
            return None
        lib = folder / f"{source.stem}_{key}.so"
        if not lib.exists():
            part = lib.with_suffix(f".{os.getpid()}")
            subprocess.run([os.getenv("CC", "cc"), "-O3", "-shared", "-fPIC", "-o", str(part), str(source), "-lm"],
                           check=True, capture_output=True, timeout=60)
            os.replace(part, lib)
        return ctypes.CDLL(str(lib))
    except (OSError, subprocess.SubprocessError):
        return None
