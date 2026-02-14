"""HTTP server for phone publisher and signaling."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from stream.source import StreamState
from stream.vio import coerce_sample
from stream.webrtc import relay_offer
from stream.web import render_index_page


def create_http_server(
    host: str,
    port: int,
    state: StreamState,
    webrtc_base: str,
    stream_name: str,
    vio_ws_port: int,
) -> ThreadingHTTPServer:
    """Create configured multithreaded HTTP server."""
    handler_class = _build_handler(state, webrtc_base, stream_name, vio_ws_port)
    return ThreadingHTTPServer((host, port), handler_class)


def _build_handler(
    state: StreamState,
    webrtc_base: str,
    stream_name: str,
    vio_ws_port: int,
) -> type[BaseHTTPRequestHandler]:
    class StreamHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send_html(render_index_page(vio_ws_port))
                return
            if self.path == "/api/status":
                self._send_json(state.status())
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/consent":
                self._handle_consent()
                return
            if self.path == "/api/vio":
                self._handle_vio()
                return
            if self.path == "/api/webrtc/publish":
                self._handle_webrtc(mode="whip")
                return
            if self.path == "/api/webrtc/play":
                self._handle_webrtc(mode="whep")
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, _format: str, *args: Any) -> None:
            return

        def _handle_consent(self) -> None:
            payload = self._read_json()
            consent = bool(payload.get("consent", False))
            user_agent = str(payload.get("user_agent", ""))
            state.set_consent(consent, user_agent)
            self._send_json({"ok": True, "consent": consent})

        def _handle_webrtc(self, mode: str) -> None:
            payload = self._read_json()
            offer_sdp = str(payload.get("sdp", "")).strip()
            if not offer_sdp:
                self._send_json(
                    {"error": "missing sdp"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                answer_sdp = relay_offer(webrtc_base, stream_name, mode, offer_sdp)
            except (RuntimeError, ValueError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.BAD_GATEWAY,
                )
                return
            if mode == "whip":
                state.ensure_decoder_started()
            self._send_json({"sdp": answer_sdp, "type": "answer"})

        def _handle_vio(self) -> None:
            payload = self._read_json()
            sample = coerce_sample(payload)
            if sample is None:
                self._send_json({"ok": False, "error": "invalid_vio"}, status=HTTPStatus.BAD_REQUEST)
                return
            state.ingest_vio_sample(sample)
            self._send_json({"ok": True})

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}

        def _send_html(self, html: str) -> None:
            data = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return StreamHandler
