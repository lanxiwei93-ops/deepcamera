"""HTTP server for visualization."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from stream.source import StreamState
from stream.webrtc import relay_offer
from visualization.render.raw.loader import load_latest_frame
from visualization.web import render_dashboard_page


def create_http_server(
    host: str,
    port: int,
    state: StreamState,
    webrtc_base: str,
    stream_name: str,
) -> ThreadingHTTPServer:
    """Create visualization HTTP server."""
    return ThreadingHTTPServer((host, port), _build_handler(state, webrtc_base, stream_name))


def _build_handler(
    state: StreamState,
    webrtc_base: str,
    stream_name: str,
) -> type[BaseHTTPRequestHandler]:
    class VisualizationHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send_html(render_dashboard_page())
                return
            if self.path.startswith("/render/raw/latest.jpg"):
                self._send_latest_raw_image()
                return
            if self.path.startswith("/render/depth/latest.jpg"):
                self._send_latest_depth_image()
                return
            if self.path == "/api/status":
                self._send_json(state.status())
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/webrtc/play":
                self._handle_play_offer()
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, _format: str, *args: Any) -> None:
            return

        def _handle_play_offer(self) -> None:
            payload = self._read_json()
            offer_sdp = str(payload.get("sdp", "")).strip()
            if not offer_sdp:
                self._send_json({"error": "missing sdp"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                answer_sdp = relay_offer(webrtc_base, stream_name, "whep", offer_sdp)
            except (RuntimeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
                return
            self._send_json({"sdp": answer_sdp, "type": "answer"})

        def _send_latest_raw_image(self) -> None:
            image = load_latest_frame(state)
            if not image:
                self._send_bytes(
                    b"",
                    status=HTTPStatus.NO_CONTENT,
                    content_type="image/jpeg",
                    cache_control="no-store",
                )
                return
            self._send_bytes(image, content_type="image/jpeg", cache_control="no-store")

        def _send_latest_depth_image(self) -> None:
            image = state.latest_depth_frame_bytes()
            if not image:
                self._send_bytes(
                    b"",
                    status=HTTPStatus.NO_CONTENT,
                    content_type="image/jpeg",
                    cache_control="no-store",
                )
                return
            self._send_bytes(image, content_type="image/jpeg", cache_control="no-store")

        def _send_html(self, html: str) -> None:
            self._send_bytes(
                html.encode("utf-8"),
                content_type="text/html; charset=utf-8",
            )

        def _send_json(
            self,
            payload: dict[str, Any],
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(
                body,
                status=status,
                content_type="application/json; charset=utf-8",
            )

        def _send_bytes(
            self,
            payload: bytes,
            status: HTTPStatus = HTTPStatus.OK,
            content_type: str = "application/octet-stream",
            cache_control: str | None = None,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                if cache_control:
                    self.send_header("Cache-Control", cache_control)
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}

    return VisualizationHandler
