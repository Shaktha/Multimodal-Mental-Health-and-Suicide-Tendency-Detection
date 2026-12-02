"""Per-browser assessment store: in memory, mirrored to results/sessions/<id>.json."""
from __future__ import annotations

import json
import threading
from datetime import datetime

from config import SESSIONS_DIR


def _jsonable(obj):
    """Convert numpy scalars/arrays (and anything else odd) into plain JSON types."""
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


class SessionStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}

    def _path(self, sid):
        return SESSIONS_DIR / f"{sid}.json"

    def get(self, sid: str) -> dict:
        with self._lock:
            if sid not in self._data:
                p = self._path(sid)
                if p.exists():
                    try:
                        self._data[sid] = json.loads(p.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        self._data[sid] = None
                if not self._data.get(sid):
                    self._data[sid] = {"created": datetime.now().isoformat(timespec="seconds"),
                                       "participant": "", "results": {}}
            return self._data[sid]

    def put(self, sid: str, key: str, result: dict):
        rec = self.get(sid)
        with self._lock:
            rec["results"][key] = _jsonable(result)
            rec["updated"] = datetime.now().isoformat(timespec="seconds")
            self._save(sid, rec)

    def set_participant(self, sid: str, name: str):
        rec = self.get(sid)
        with self._lock:
            rec["participant"] = name
            self._save(sid, rec)

    def remove(self, sid: str, key: str):
        rec = self.get(sid)
        with self._lock:
            rec["results"].pop(key, None)
            self._save(sid, rec)

    def clear(self, sid: str):
        with self._lock:
            self._data.pop(sid, None)
            p = self._path(sid)
            if p.exists():
                p.unlink()

    def _save(self, sid, rec):
        try:
            self._path(sid).write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
        except OSError:
            pass
