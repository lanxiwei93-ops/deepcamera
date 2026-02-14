"""HTTP server for point-cloud WebGL viewer."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from analysis.depth.map.tool.data import build_payload, list_frames
from analysis.depth.map.tool.web import render_page


def run_server(host: str, port: int, pointcloud_dir: Path) -> None:
    """Start serving the point-cloud inspection tool."""
    server = ThreadingHTTPServer((host, port), _build_handler(pointcloud_dir.resolve()))
    print(f"PointCloud tool: http://{host}:{port}")
    print(f"PointCloud dir : {pointcloud_dir.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("PointCloud tool stopped.")
    finally:
        server.shutdown()


def main() -> None:
    args = _parse_args()
    run_server(args.host, args.port, Path(args.pointcloud_dir))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DEEPCAMERA point-cloud web tool")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8010, help="Bind port")
    parser.add_argument(
        "--pointcloud-dir",
        default="stream_runtime/pointcloud",
        help="Directory that stores frame_*.ply/json",
    )
    return parser.parse_args()


def _build_handler(pointcloud_dir: Path) -> type[BaseHTTPRequestHandler]:
    class ToolHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(render_page())
                return
            if parsed.path == "/api/frames":
                self._handle_frames()
                return
            if parsed.path == "/api/points":
                self._handle_points(parsed.query)
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, _format: str, *args: Any) -> None:
            return

        def _handle_frames(self) -> None:
            records = list_frames(pointcloud_dir)
            payload = {
                "pointcloud_dir": str(pointcloud_dir),
                "frame_count": len(records),
                "frames": [
                    {
                        "file_name": item.file_name,
                        "frame_id": item.frame_id,
                        "epoch_ms": item.epoch_ms,
                        "point_count": item.point_count,
                        "confidence": item.confidence,
                    }
                    for item in records
                ],
            }
            self._send_json(payload)

        def _handle_points(self, raw_query: str) -> None:
            query = parse_qs(raw_query, keep_blank_values=False)
            frame = _query_text(query, "frame", "all")
            stride = _query_int(query, "stride", 4, min_value=1, max_value=64)
            max_points = _query_int(query, "max_points", 250000, min_value=1000, max_value=3000000)
            payload = build_payload(pointcloud_dir, frame, stride, max_points)
            self._send_json(payload)

        def _send_html(self, html: str) -> None:
            self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _send_bytes(
            self,
            payload: bytes,
            content_type: str,
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

    return ToolHandler


def _query_text(query: dict[str, list[str]], key: str, default: str) -> str:
    values = query.get(key)
    if not values:
        return default
    text = values[0].strip()
    return text if text else default


def _query_int(
    query: dict[str, list[str]],
    key: str,
    default: int,
    min_value: int,
    max_value: int,
) -> int:
    values = query.get(key)
    if not values:
        return default
    try:
        parsed = int(values[0])
    except ValueError:
        return default
    return max(min(parsed, max_value), min_value)


if __name__ == "__main__":
    main()
