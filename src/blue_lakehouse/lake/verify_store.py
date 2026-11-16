"""Persistent (sqlite) + in-memory cache of VLM verification verdicts keyed by (event_id, query)."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional


class VerificationStore:
    def __init__(self, path):
        self.path = Path(path)
        self._mem: dict = {}
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._conn() as c:
                c.execute("CREATE TABLE IF NOT EXISTS verdicts (event_id TEXT, query TEXT, data TEXT, "
                          "PRIMARY KEY (event_id, query))")
        except Exception:
            pass

    def _conn(self):
        return sqlite3.connect(str(self.path), timeout=10)

    def get(self, event_id: str, query: Optional[str] = None) -> Optional[dict]:
        """Exact (event_id, query) hit, or (query=None) the most recently stored verdict for the event."""
        with self._lock:
            if query is not None and (event_id, query) in self._mem:
                return dict(self._mem[(event_id, query)], cached=True)
            if query is None:
                for (e, _q), v in reversed(list(self._mem.items())):
                    if e == event_id:
                        return dict(v, cached=True)
            try:
                with self._conn() as c:
                    if query is None:
                        row = c.execute("SELECT query,data FROM verdicts WHERE event_id=? ORDER BY rowid DESC LIMIT 1", (event_id,)).fetchone()
                    else:
                        row = c.execute("SELECT query,data FROM verdicts WHERE event_id=? AND query=?", (event_id, query)).fetchone()
                if row:
                    v = json.loads(row[1])
                    self._mem[(event_id, row[0])] = v
                    return dict(v, cached=True)
            except Exception:
                pass
        return None

    def put(self, event_id: str, query: str, verdict: dict) -> None:
        with self._lock:
            self._mem[(event_id, query)] = dict(verdict)
            try:
                with self._conn() as c:
                    c.execute("INSERT OR REPLACE INTO verdicts VALUES (?,?,?)", (event_id, query, json.dumps(verdict)))
            except Exception:
                pass
