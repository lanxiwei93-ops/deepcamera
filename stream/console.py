"""Console output utilities."""

from __future__ import annotations

import sys


def print_startup_banner(
    bind_host: str,
    bind_port: int,
    phone_url: str,
    mtx_ok: bool,
    mtx_message: str,
    scheme: str,
) -> None:
    """Print startup summary."""
    print("=" * 54)
    print("DEEPCAMERA STARTED")
    print(f"HTTP bind      : {scheme}://{bind_host}:{bind_port}")
    print(f"PHONE OPEN URL : {phone_url}")
    if "://127.0.0.1:" in phone_url:
        print("NETWORK        : no LAN IP detected, check Wi-Fi or adapter")
    if scheme == "https":
        print("TLS            : self-signed cert enabled")
        print("IOS TIP        : first open may show trust warning, choose continue")
    if mtx_ok:
        print(f"MediaMTX       : READY ({mtx_message})")
    else:
        print(f"MediaMTX       : MISSING ({mtx_message})")
    print("=" * 54)


def print_qr_for_url(url: str) -> None:
    """Print url as terminal QR when qrcode is installed."""
    try:
        import qrcode
    except ImportError:
        print("QR             : unavailable (install: pip install qrcode)")
        return
    print("QR UTF8        : scan this in terminal")
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    _ensure_utf8_stdout()
    qr.print_ascii(invert=True)


def _ensure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            return

