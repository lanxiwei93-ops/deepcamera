"""Load raw frame bytes from stream processor outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from stream.source import StreamState


def latest_frame_path(state: StreamState) -> Optional[Path]:
    """Return latest frame path if available."""
    status = state.status()
    decoder_status = status.get("decoder", {}) if isinstance(status, dict) else {}
    processor_status = status.get("processor", {}) if isinstance(status, dict) else {}
    latest = decoder_status.get("latest_frame_path") or processor_status.get("latest_frame_path")
    if not latest:
        return None
    return Path(str(latest))


def load_latest_frame(state: StreamState) -> bytes:
    """Return latest frame bytes or empty bytes."""
    snapshot = state.latest_decoder_frame_bytes()
    if snapshot:
        return snapshot
    path = latest_frame_path(state)
    if path is None or not path.exists():
        return b""
    try:
        return path.read_bytes()
    except OSError:
        return b""
