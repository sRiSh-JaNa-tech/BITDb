"""Low-level ctypes bindings for libbitdb (pure C++17 core shared library)."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
from pathlib import Path
from typing import Optional


def _candidate_lib_paths() -> list[Path]:
    env_path = os.environ.get("BITDB_LIB_PATH")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))

    system = platform.system()
    if system == "Windows":
        names = ["libbitdb.dll", "bitdb.dll"]
    elif system == "Darwin":
        names = ["libbitdb.dylib", "libbitdb.so"]
    else:
        names = ["libbitdb.so"]

    here = Path(__file__).resolve().parent
    repo_root = here.parent
    search_dirs = [
        here,
        repo_root / "BitDB" / "build",
        repo_root / "BitDB" / "build_cmake",
        repo_root / "BitDB" / "build_cmake" / "Release",
        repo_root / "build",
    ]
    for d in search_dirs:
        for n in names:
            candidates.append(d / n)
    return candidates


def _register_windows_dll_dirs(lib_path: Path) -> None:
    if platform.system() != "Windows" or not hasattr(os, "add_dll_directory"):
        return
    dirs_to_add = [lib_path.parent]
    gxx = shutil.which("g++")
    if gxx:
        dirs_to_add.append(Path(gxx).resolve().parent)
    for d in dirs_to_add:
        if d.is_dir():
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass


class NativeBitDB:
    """Singleton ctypes wrapper over libbitdb C ABI."""

    _instance: Optional["NativeBitDB"] = None

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        resolved: Optional[Path] = lib_path
        if resolved is None:
            for c in _candidate_lib_paths():
                if c.is_file():
                    resolved = c
                    break
        if resolved is None or not resolved.is_file():
            raise RuntimeError(
                "Could not locate libbitdb shared library. "
                "Build BitDB first (BitDB/build.bat or BitDB/build.sh) or set BITDB_LIB_PATH."
            )

        _register_windows_dll_dirs(resolved)
        self.lib_path = resolved
        self.lib = ctypes.CDLL(str(resolved))
        self._bind_signatures()

    @classmethod
    def get(cls, lib_path: Optional[Path] = None) -> "NativeBitDB":
        if cls._instance is None or lib_path is not None:
            cls._instance = cls(lib_path)
        return cls._instance

    def _bind_signatures(self) -> None:
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int = ctypes.c_int
        c_uint32 = ctypes.c_uint32
        c_float = ctypes.c_float
        c_float_p = ctypes.POINTER(ctypes.c_float)
        c_char_pp = ctypes.POINTER(ctypes.c_char_p)

        self.lib.bitdb_version.argtypes = []
        self.lib.bitdb_version.restype = c_char_p

        self.lib.bitdb_last_error.argtypes = []
        self.lib.bitdb_last_error.restype = c_char_p

        self.lib.bitdb_free_string.argtypes = [c_void_p]
        self.lib.bitdb_free_string.restype = None

        self.lib.bitdb_open.argtypes = [c_char_p]
        self.lib.bitdb_open.restype = c_void_p

        self.lib.bitdb_close.argtypes = [c_void_p]
        self.lib.bitdb_close.restype = None

        self.lib.bitdb_create_collection.argtypes = [c_void_p, c_char_p]
        self.lib.bitdb_create_collection.restype = c_int

        self.lib.bitdb_delete_collection.argtypes = [c_void_p, c_char_p]
        self.lib.bitdb_delete_collection.restype = c_int

        self.lib.bitdb_list_collections_json.argtypes = [c_void_p]
        self.lib.bitdb_list_collections_json.restype = c_void_p

        self.lib.bitdb_collection_stats_json.argtypes = [c_void_p, c_char_p]
        self.lib.bitdb_collection_stats_json.restype = c_void_p

        self.lib.bitdb_upsert_batch.argtypes = [
            c_void_p, c_char_p, c_uint32, c_char_pp, c_float_p, c_uint32, c_char_pp, c_char_pp
        ]
        self.lib.bitdb_upsert_batch.restype = c_int

        self.lib.bitdb_get_json.argtypes = [c_void_p, c_char_p, c_uint32, c_char_pp, c_int]
        self.lib.bitdb_get_json.restype = c_void_p

        self.lib.bitdb_delete.argtypes = [c_void_p, c_char_p, c_uint32, c_char_pp]
        self.lib.bitdb_delete.restype = c_int

        self.lib.bitdb_search_json.argtypes = [
            c_void_p, c_char_p, c_float_p, c_uint32, c_uint32, c_uint32,
            c_char_p, c_char_p, c_float, c_int
        ]
        self.lib.bitdb_search_json.restype = c_void_p

        self.lib.bitdb_compact.argtypes = [c_void_p, c_char_p, c_int]
        self.lib.bitdb_compact.restype = c_int

        self.lib.bitdb_export_snapshot.argtypes = [c_void_p, c_char_p, c_char_p]
        self.lib.bitdb_export_snapshot.restype = c_int

        self.lib.bitdb_import_snapshot.argtypes = [c_void_p, c_char_p, c_char_p]
        self.lib.bitdb_import_snapshot.restype = c_int

    def take_string(self, ptr: Optional[int]) -> Optional[str]:
        if not ptr:
            return None
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return raw.decode("utf-8") if raw is not None else ""
        finally:
            self.lib.bitdb_free_string(ptr)

    def last_error(self) -> str:
        raw = self.lib.bitdb_last_error()
        return raw.decode("utf-8") if raw else ""

    def version(self) -> str:
        raw = self.lib.bitdb_version()
        return raw.decode("utf-8") if raw else "unknown"
