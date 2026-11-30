"""Optional, dependency-free dashboard API.

The dashboard is a read-only observability client.  It is not required to run
D-MoE and never mutates models or experiments.  All responses are JSON except
the static single-page UI.
"""

from __future__ import annotations

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "Cache-Control": "no-store",
}

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}


class DashboardServer:
    def __init__(
        self,
        snapshot_provider: Callable[[], dict[str, Any]],
        host: str = "127.0.0.1",
        port: int = 8765,
        prometheus_provider: Callable[[], str] | None = None,
        allow_non_loopback: bool = False,
    ) -> None:
        loopback = {"127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1"}
        if host not in loopback and not allow_non_loopback:
            raise ValueError(
                "Refusing to bind the unauthenticated dashboard to a non-loopback address. "
                "Use an authenticated reverse proxy or pass allow_non_loopback=True explicitly."
            )
        self.snapshot_provider = snapshot_provider
        self.prometheus_provider = prometheus_provider
        self.host = host
        self.port = port
        self.allow_non_loopback = allow_non_loopback
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "DMOE-Dashboard/3.0"
            sys_version = ""

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                # Keep the server quiet; observability goes through the API.
                return

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                for key, value in _SECURITY_HEADERS.items():
                    self.send_header(key, value)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _json(self, payload: Any, status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                self._send(status, body, "application/json; charset=utf-8")

            def _static(self, path: str) -> bool:
                relative = path.lstrip("/") or "index.html"
                if ".." in relative.split("/") or relative.startswith("/"):
                    return False
                static_root = os.path.realpath(STATIC_DIR)
                candidate = os.path.realpath(os.path.join(static_root, relative))
                if not candidate.startswith(static_root + os.sep):
                    return False
                if not os.path.isfile(candidate):
                    return False
                with open(candidate, "rb") as handle:
                    body = handle.read()
                content_type = _CONTENT_TYPES.get(os.path.splitext(candidate)[1].lower(), "application/octet-stream")
                self._send(200, body, content_type)
                return True

            def do_HEAD(self) -> None:  # noqa: N802
                self.do_GET()

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/api/health":
                    self._json({"status": "ok", "service": "dmoe-dashboard"})
                    return
                if parsed.path == "/api/snapshot":
                    try:
                        self._json(outer.snapshot_provider())
                    except Exception:  # noqa: BLE001 - do not disclose internals
                        self._json({"error": "snapshot_unavailable"}, 503)
                    return
                if parsed.path == "/api/prometheus":
                    if outer.prometheus_provider is None:
                        self._json({"error": "metrics_disabled"}, 404)
                        return
                    body = outer.prometheus_provider().encode("utf-8")
                    self._send(200, body, "text/plain; version=0.0.4; charset=utf-8")
                    return
                if parsed.path.startswith("/api/"):
                    self._json({"error": "not_found"}, 404)
                    return
                if self._static(parsed.path):
                    return
                self._json({"error": "not_found"}, 404)

            def do_POST(self) -> None:  # noqa: N802
                self._json({"error": "read_only"}, HTTPStatus.METHOD_NOT_ALLOWED)

        return Handler

    def start(self, background: bool = True) -> "DashboardServer":
        self._server = ThreadingHTTPServer((self.host, self.port), self._handler())
        self.port = self._server.server_address[1]
        if background:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="dmoe-dashboard")
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        if self._server is None:
            self.start(background=False)
        assert self._server is not None
        self._server.serve_forever()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> "DashboardServer":
        return self.start(background=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def serve_snapshot_file(path: str, host: str = "127.0.0.1", port: int = 8765, allow_non_loopback: bool = False) -> None:
    def provider() -> dict[str, Any]:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    server = DashboardServer(provider, host=host, port=port, allow_non_loopback=allow_non_loopback)
    print(f"D-MoE dashboard: http://{host}:{port}")
    server.serve_forever()
