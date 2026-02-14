"""TLS certificate creation and HTTPS wrapping."""

from __future__ import annotations

import datetime as dt
import ipaddress
import ssl
from pathlib import Path

def ensure_self_signed_cert(cert_path: Path, key_path: Path, hosts: list[str]) -> None:
    """Create a self-signed cert when files are missing."""
    if cert_path.exists() and key_path.exists():
        return
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "HTTPS requires `cryptography`. Install it with `pip install cryptography` "
            "or run with `--no-https`."
        ) from exc
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DEEPCAMERA Local")])
    san = _build_san(hosts)
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=1))
        .not_valid_after(now + dt.timedelta(days=3650))
        .add_extension(san, critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)
    key_bytes = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    cert_path.write_bytes(cert_bytes)
    key_path.write_bytes(key_bytes)


def enable_https(server: object, cert_path: Path, key_path: Path) -> None:
    """Wrap an HTTPServer socket with TLS."""
    context = build_server_ssl_context(cert_path, key_path)
    server.socket = context.wrap_socket(server.socket, server_side=True)


def build_server_ssl_context(cert_path: Path, key_path: Path) -> ssl.SSLContext:
    """Build TLS server context from cert/key pair."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return context


def _build_san(hosts: list[str]) -> object:
    from cryptography import x509

    values: list[object] = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    for host in hosts:
        if not host:
            continue
        try:
            values.append(x509.IPAddress(ipaddress.ip_address(host)))
            continue
        except ValueError:
            values.append(x509.DNSName(host))
    return x509.SubjectAlternativeName(values)
