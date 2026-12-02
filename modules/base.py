"""Lazy-loading base class shared by every model module.

A module loads its model the first time it is used, not at start-up. If a
library or model file is missing, only that module is reported as unavailable
and the rest of the website keeps working.
"""
from __future__ import annotations

import importlib.util
import threading
import traceback


class ModuleUnavailable(RuntimeError):
    """Raised when a module cannot run (missing package or model file)."""


class BaseModule:
    key = "base"
    title = "Base"
    packages: tuple[str, ...] = ()      # importable names required at runtime

    def __init__(self):
        self._lock = threading.RLock()
        self._loaded = False
        self.load_error: str | None = None

    # -- availability -------------------------------------------------
    def missing_packages(self) -> list[str]:
        return [p for p in self.packages if importlib.util.find_spec(p) is None]

    def missing_files(self) -> list[str]:
        return []

    def status(self) -> dict:
        mp, mf = self.missing_packages(), self.missing_files()
        ready = not mp and not mf and self.load_error is None
        return {"key": self.key, "title": self.title, "ready": ready,
                "loaded": self._loaded, "missing_packages": mp,
                "missing_files": mf, "error": self.load_error}

    # -- loading ------------------------------------------------------
    def ensure_loaded(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            mp, mf = self.missing_packages(), self.missing_files()
            if mp or mf:
                parts = []
                if mp:
                    parts.append("missing Python package(s): " + ", ".join(mp))
                if mf:
                    parts.append("missing model file(s): " + ", ".join(mf))
                raise ModuleUnavailable(f"{self.title} is not available - " + "; ".join(parts))
            try:
                self._load()
                self._loaded = True
                self.load_error = None
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self.load_error = f"{type(exc).__name__}: {exc}"
                raise ModuleUnavailable(f"{self.title} failed to load - {self.load_error}") from exc

    def _load(self):
        raise NotImplementedError
