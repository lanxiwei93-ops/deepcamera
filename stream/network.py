"""Network helpers for phone access URL selection."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import subprocess


def select_primary_lan_ip(phone_host: str) -> str:
    if phone_host:
        return phone_host
    if os.name == "nt":
        gw_ips = windows_gateway_ips()
        primary_gw_ips = [ip for ip, alias in gw_ips if is_primary_alias(alias)]
        for ip in primary_gw_ips:
            if is_phone_reachable_ipv4(ip):
                return ip
        for ip, _alias in gw_ips:
            if is_phone_reachable_ipv4(ip):
                return ip
    host_ips = collect_hostname_ips()
    private_host_ips = [ip for ip in host_ips if is_phone_reachable_ipv4(ip)]
    if private_host_ips:
        return private_host_ips[0]
    route_ips = collect_route_ips()
    private_route_ips = [ip for ip in route_ips if is_phone_reachable_ipv4(ip)]
    if private_route_ips:
        return private_route_ips[0]
    return "127.0.0.1"


def collect_hostname_ips() -> set[str]:
    values: set[str] = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except socket.gaierror:
        return values
    for info in infos:
        ip = info[4][0]
        if is_phone_reachable_ipv4(ip):
            values.add(ip)
    return values


def collect_route_ips() -> set[str]:
    values: set[str] = set()
    probes = ["8.8.8.8", "1.1.1.1", "223.5.5.5"]
    for probe in probes:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect((probe, 80))
            ip = sock.getsockname()[0]
            if is_phone_reachable_ipv4(ip):
                values.add(ip)
        except OSError:
            continue
        finally:
            sock.close()
    return values


def windows_gateway_ips() -> list[tuple[str, str]]:
    cmd = (
        "$items = Get-NetIPConfiguration | Where-Object { "
        "$_.IPv4DefaultGateway -ne $null -and $_.IPv4Address -ne $null "
        "} | ForEach-Object { "
        "[PSCustomObject]@{ InterfaceAlias=$_.InterfaceAlias; IPv4=$_.IPv4Address.IPAddress } "
        "}; $items | ConvertTo-Json -Compress"
    )
    try:
        raw_bytes = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", cmd],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    raw = _decode_windows_output(raw_bytes).strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = payload if isinstance(payload, list) else [payload]
    result: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        ip = str(item.get("IPv4", "")).strip()
        alias = str(item.get("InterfaceAlias", "")).strip()
        if ip:
            result.append((ip, alias))
    return result


def _decode_windows_output(payload: bytes) -> str:
    for encoding in ("utf-8", "gbk", "cp936", "utf-16le"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("utf-8", errors="ignore")


def is_primary_alias(alias: str) -> bool:
    lower = alias.lower()
    bad_terms = [
        "vethernet",
        "hyper-v",
        "virtual",
        "vmware",
        "virtualbox",
        "docker",
        "wsl",
        "tailscale",
        "zerotier",
        "loopback",
        "meta",
    ]
    return not any(term in lower for term in bad_terms)


def is_phone_reachable_ipv4(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return False
    if ip.version != 4:
        return False
    if ip.is_loopback or ip.is_link_local:
        return False
    if ip in ipaddress.ip_network("198.18.0.0/15"):
        return False
    return ip.is_private


def phone_access_url(host: str, port: int, lan_ip: str, scheme: str) -> str:
    if host in {"0.0.0.0", "::"}:
        return f"{scheme}://{lan_ip}:{port}"
    return f"{scheme}://{host}:{port}"


def cert_hosts(bind_host: str, phone_host: str) -> list[str]:
    values = ["localhost", "127.0.0.1"]
    if bind_host not in {"0.0.0.0", "::"}:
        values.append(bind_host)
    if phone_host:
        values.append(phone_host)
    lan_ip = select_primary_lan_ip(phone_host)
    if lan_ip:
        values.append(lan_ip)
    return values
