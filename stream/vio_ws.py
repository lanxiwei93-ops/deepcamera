"""WebSocket service for receiving mobile VIO stream."""

from __future__ import annotations

import asyncio
import json
import ssl
import threading
from typing import Any

from stream.source import StreamState
from stream.vio import coerce_sample

try:
    import websockets
except ImportError:  # pragma: no cover
    websockets = None


class VioWebSocketServer:
    """Background WebSocket server that ingests VIO samples."""

    def __init__(
        self,
        host: str,
        port: int,
        state: StreamState,
        tls_context: ssl.SSLContext | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.state = state
        self._tls_context = tls_context
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error = ""
        self._running = False
        self._connections = 0
        self._ingested = 0

    def start(self) -> None:
        """Start websocket server thread."""
        if self._thread and self._thread.is_alive():
            return
        if websockets is None:
            self._error = "websockets package not installed"
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_thread, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop websocket server thread."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def status(self) -> dict[str, Any]:
        """Return server health and counters."""
        return {
            "running": self._running,
            "host": self.host,
            "port": self.port,
            "connections": self._connections,
            "ingested": self._ingested,
            "last_error": self._error,
            "secure": self._tls_context is not None,
            "enabled": websockets is not None,
        }

    def _run_thread(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            self._running = False

    async def _main(self) -> None:
        if websockets is None:
            return
        self._running = True
        self._error = ""
        async with websockets.serve(
            self._handler,
            self.host,
            self.port,
            max_size=1024 * 16,
            ssl=self._tls_context,
        ):
            while not self._stop_event.is_set():
                await asyncio.sleep(0.2)
        self._running = False

    async def _handler(self, websocket: Any) -> None:
        self._connections += 1
        try:
            async for message in websocket:
                self._on_message(message)
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
        finally:
            self._connections = max(0, self._connections - 1)

    def _on_message(self, message: Any) -> None:
        if not isinstance(message, str):
            return
        try:
            payload = json.loads(message)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        sample = coerce_sample(payload)
        if sample is None:
            return
        self.state.ingest_vio_sample(sample)
        self._ingested += 1
