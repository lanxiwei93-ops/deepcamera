"""Relay SDP offers to MediaMTX WHIP/WHEP endpoints."""

from __future__ import annotations

import urllib.error
import urllib.request


def relay_offer(webrtc_base: str, stream_name: str, mode: str, offer_sdp: str) -> str:
    """Relay SDP offer and return SDP answer."""
    target = _endpoint_url(webrtc_base, stream_name, mode)
    payload = _normalize_sdp(offer_sdp)
    req = urllib.request.Request(
        target,
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/sdp"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read().decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"relay failed {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"relay failed: {exc.reason}") from exc


def _endpoint_url(webrtc_base: str, stream_name: str, mode: str) -> str:
    normalized = webrtc_base.rstrip("/")
    if mode not in {"whip", "whep"}:
        raise ValueError(f"invalid mode: {mode}")
    return f"{normalized}/{stream_name}/{mode}"


def _normalize_sdp(raw_sdp: str) -> str:
    cleaned = raw_sdp.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not cleaned:
        return ""
    return cleaned.replace("\n", "\r\n") + "\r\n"
