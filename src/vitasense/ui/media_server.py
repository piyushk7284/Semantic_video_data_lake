"""Tiny localhost HTTP server (Range + CORS) that serves ONLY explicitly registered files.

Streamlit's own media handler has no reliable Range support for arbitrary paths, so videos are
served from here and played straight from the original file (no re-encoding).
"""
from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

_ALLOWED_EXT = {".mp4", ".webm", ".mov", ".m4v", ".mkv", ".avi", ".jpg", ".jpeg", ".png", ".webp"}
_REG: dict[str, str] = {}
_LOCK = threading.Lock()
_SERVER: "ThreadingHTTPServer | None" = None
_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class _QuietServer(ThreadingHTTPServer):
    """Browsers routinely drop video connections (seek, tab change); don't print those as tracebacks."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # silence
        pass

    def _resolve(self):
        name = urlsplit(self.path).path.rsplit("/", 1)[-1]
        p = _REG.get(name.split(".")[0])
        return Path(p) if p and os.path.isfile(p) else None

    def _head(self, code, size, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "public, max-age=300")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self._serve(body=False)

    def do_GET(self):
        self._serve(body=True)

    def _serve(self, body: bool):
        p = self._resolve()
        if p is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        size = p.stat().st_size
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        start, end, code, extra = 0, size - 1, 200, {}
        rng = self.headers.get("Range")
        if rng:
            m = _RANGE.match(rng.strip())
            if not m or (not m.group(1) and not m.group(2)):
                return self._head(416, 0, ctype, {"Content-Range": f"bytes */{size}"})
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # suffix range
                start = max(size - int(m.group(2)), 0)
            if start >= size or start > end:
                return self._head(416, 0, ctype, {"Content-Range": f"bytes */{size}"})
            code, extra = 206, {"Content-Range": f"bytes {start}-{end}/{size}"}
        n = end - start + 1
        self._head(code, n, ctype, extra)
        if not body:
            return
        try:
            with open(p, "rb") as f:
                f.seek(start)
                left = n
                while left > 0:
                    chunk = f.read(min(262144, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def start(port: int = 0) -> int:
    """Start (once per process) and return the port."""
    global _SERVER
    with _LOCK:
        if _SERVER is None:
            port = port or int(os.environ.get("VITASENSE_MEDIA_PORT", 0) or 0)
            _SERVER = _QuietServer(("127.0.0.1", port), _Handler)
            _SERVER.daemon_threads = True
            threading.Thread(target=_SERVER.serve_forever, daemon=True, name="media-server").start()
        return _SERVER.server_address[1]


def url_for(path: str | os.PathLike | None) -> str:
    """Register a file and return its URL ('' if missing / disallowed type)."""
    if not path:
        return ""
    p = Path(path)
    if p.suffix.lower() not in _ALLOWED_EXT or not p.is_file():
        return ""
    real = str(p.resolve())
    tok = hashlib.sha1(real.encode()).hexdigest()[:16]
    _REG[tok] = real
    host = os.environ.get("VITASENSE_MEDIA_HOST", "127.0.0.1")
    return f"http://{host}:{start()}/{tok}{p.suffix.lower()}"
