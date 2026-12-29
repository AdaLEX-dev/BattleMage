"""ctypes wrapper around battlemage_capi.dll (synchronous bm_* C ABI)."""
from __future__ import annotations

import ctypes
import json
import os
import threading
from pathlib import Path
from typing import Callable

from .common import DEFAULT_CTX, capi_dll_path, oneapi_bin_candidates

_TOKEN_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)

_dll_lock = threading.Lock()
_dll = None
_dll_path: str | None = None
_dll_dirs: list = []


def load_dll(path: Path | None = None):
    """Load (once) and return the battlemage_capi.dll handle with argtypes configured."""
    global _dll, _dll_path
    p = Path(path) if path is not None else capi_dll_path()
    with _dll_lock:
        if _dll is not None and _dll_path == str(p):
            return _dll
        for d in [p.parent] + [x for x in oneapi_bin_candidates() if x.is_dir()]:
            try:
                _dll_dirs.append(os.add_dll_directory(str(d)))
            except (AttributeError, FileNotFoundError, OSError):
                pass
        dll = ctypes.CDLL(str(p))
        dll.bm_capi_version.argtypes = []
        dll.bm_capi_version.restype = ctypes.c_int
        dll.bm_is_loaded.argtypes = []
        dll.bm_is_loaded.restype = ctypes.c_int
        dll.bm_unload.argtypes = []
        dll.bm_unload.restype = ctypes.c_int
        dll.bm_load.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        dll.bm_load.restype = ctypes.c_int
        dll.bm_generate_messages.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        dll.bm_generate_messages.restype = ctypes.c_int
        dll.bm_last_stats_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        dll.bm_last_stats_json.restype = ctypes.c_int
        if dll.bm_capi_version() != 1:
            raise RuntimeError(f"unsupported battlemage_capi version from {p}")
        _dll = dll
        _dll_path = str(p)
        return dll


class BattlemageEngine:
    """Single-model in-process engine (callers serialize through the internal lock)."""

    def __init__(self, dll_path: Path | None = None):
        self.dll_path = Path(dll_path) if dll_path is not None else capi_dll_path()
        self.dll = load_dll(self.dll_path)
        self._lock = threading.RLock()
        self.loaded = False
        self.model_path: str = ""
        self.ctx: int = 0

    def load(self, model_path: str | Path, ctx: int = DEFAULT_CTX) -> tuple[bool, str]:
        err = ctypes.create_string_buffer(2048)
        with self._lock:
            rc = self.dll.bm_load(str(model_path).encode("utf-8"), int(ctx), 2, 0, err, len(err))
            self.loaded = rc == 0
            self.model_path = str(model_path) if rc == 0 else ""
            self.ctx = int(ctx) if rc == 0 else 0
        return rc == 0, err.value.decode("utf-8", "replace")

    def unload(self) -> None:
        with self._lock:
            try:
                self.dll.bm_unload()
            finally:
                self.loaded = False
                self.model_path = ""

    def is_loaded(self) -> bool:
        try:
            return bool(self.dll.bm_is_loaded())
        except Exception:
            return False

    def generate(
        self,
        system_prompt: str,
        messages: list[dict],
        max_tokens: int = 2048,
        temperature: float = 0.6,
        enable_thinking: bool = False,
        on_bytes: Callable[[bytes], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str, str]:
        """Run one generation. Returns (ok, error, raw_text)."""
        err = ctypes.create_string_buffer(4096)
        raw_parts: list[bytes] = []

        def _tok(ptr, ln, _user):
            if ptr and ln:
                data = ctypes.string_at(ptr, ln)
                raw_parts.append(data)
                if on_bytes is not None:
                    try:
                        on_bytes(data)
                    except Exception:
                        pass

        cb = _TOKEN_CB(_tok)
        cancel_cb = None
        if cancel_event is not None:
            cancel_cb = _CANCEL_CB(lambda _u: 1 if cancel_event.is_set() else 0)
        msgs_json = json.dumps(messages, ensure_ascii=False)
        with self._lock:
            rc = self.dll.bm_generate_messages(
                system_prompt.encode("utf-8"),
                msgs_json.encode("utf-8"),
                int(max_tokens),
                float(temperature),
                1 if enable_thinking else 0,
                ctypes.cast(cb, ctypes.c_void_p),
                ctypes.cast(cancel_cb, ctypes.c_void_p) if cancel_cb is not None else None,
                None,
                err,
                len(err),
            )
        raw = b"".join(raw_parts).decode("utf-8", "replace")
        return rc == 0, err.value.decode("utf-8", "replace"), raw

    def stats(self) -> dict:
        buf = ctypes.create_string_buffer(4096)
        n = ctypes.c_size_t(0)
        try:
            dll = self.dll
            rc = dll.bm_last_stats_json(buf, len(buf), ctypes.byref(n))
        except Exception:
            return {}
        if rc != 0:
            return {}
        try:
            return json.loads(buf.value.decode("utf-8", "replace"))
        except Exception:
            return {}
