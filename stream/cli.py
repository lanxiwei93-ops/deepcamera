"""CLI and service bootstrap."""

from __future__ import annotations

import argparse
import ssl
import threading
from pathlib import Path

from analysis.decoder.ffmpeg_decoder import FfmpegFrameDecoder
from stream.console import print_qr_for_url, print_startup_banner
from stream.depth_bootstrap import bind_depth_callback, build_depth_service
from stream.mediamtx import MediaMTXRunner
from stream.network import cert_hosts, phone_access_url, select_primary_lan_ip
from stream.server import create_http_server
from stream.source import StreamState
from stream.tls import build_server_ssl_context, enable_https, ensure_self_signed_cert
from stream.vio_ws import VioWebSocketServer
from visualization.server import create_http_server as create_visualization_server


def run() -> None:
    """Parse args and run all services."""
    args = _parse_args()
    runtime_dir = Path(args.runtime_dir).resolve()
    state = StreamState(runtime_dir=runtime_dir)
    rtsp_input_url = _effective_rtsp_input_url(args.rtsp_input_url, args.stream_name)
    cert_path = Path(args.tls_cert).resolve()
    key_path = Path(args.tls_key).resolve()
    vio_tls_context = None
    https_enabled = args.https
    if https_enabled:
        try:
            ensure_self_signed_cert(cert_path, key_path, cert_hosts(args.host, args.phone_host))
            vio_tls_context = build_server_ssl_context(cert_path, key_path)
        except RuntimeError as exc:
            print(f"[stream] HTTPS disabled: {exc}")
            https_enabled = False

    mtx = MediaMTXRunner(
        runtime_dir=runtime_dir,
        binary=args.mediamtx_bin,
        stream_name=args.stream_name,
    )
    mtx_ok, mtx_message = mtx.start()
    decoder = _build_decoder(args, rtsp_input_url, runtime_dir)
    state.set_decoder(decoder)
    depth_service = build_depth_service(args, runtime_dir)
    if depth_service:
        state.set_depth_service(depth_service)
        decoder.register_frame_callback(bind_depth_callback(state, depth_service))
    vio_ws = _build_vio_ws(args, state, vio_tls_context)
    if vio_ws:
        state.set_vio_server(vio_ws)
        vio_ws.start()

    server = create_http_server(
        args.host,
        args.port,
        state,
        args.mtx_webrtc_base,
        args.stream_name,
        args.vio_ws_port if vio_ws else 0,
    )
    viz_server = create_visualization_server(
        args.viz_host,
        args.viz_port,
        state,
        args.mtx_webrtc_base,
        args.stream_name,
    )
    viz_thread = threading.Thread(target=viz_server.serve_forever, daemon=True)
    viz_thread.start()
    scheme = "http"
    if https_enabled:
        enable_https(server, cert_path, key_path)
        scheme = "https"
    lan_ip = select_primary_lan_ip(args.phone_host)
    phone_url = phone_access_url(args.host, args.port, lan_ip, scheme)
    viz_url = f"http://{args.viz_host}:{args.viz_port}"
    print_startup_banner(args.host, args.port, phone_url, mtx_ok, mtx_message, scheme)
    print(f"VISUALIZATION  : {viz_url}")
    print(f"STREAM NAME    : {args.stream_name}")
    print(f"RTSP DECODER   : {rtsp_input_url}")
    print("DECODER BACKEND: ffmpeg")
    print(f"FFMPEG HWACCEL : {args.ffmpeg_hwaccel}")
    print(f"DEPTH ENABLED  : {bool(depth_service)}")
    print(f"VIO WS ENABLED : {bool(vio_ws)}")
    if vio_ws:
        print(f"VIO WS PORT    : {args.vio_ws_port}")
    if depth_service:
        print(
            "DEPTH CONFIG   : "
            f"fps={args.depth_target_fps}, width={args.depth_process_width}, "
            f"colormap={args.depth_colormap}, overlay={args.depth_overlay}, "
            f"hwaccel={args.depth_hwaccel}, mono_model={args.depth_mono_model_name}, "
            f"mono_force_cpu={args.depth_mono_force_cpu}"
        )
    print_qr_for_url(phone_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        server.shutdown()
        viz_server.shutdown()
        if vio_ws:
            vio_ws.stop()
        if depth_service:
            depth_service.stop()
        decoder.stop()
        mtx.stop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DEEPCAMERA stream service")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind host")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port")
    parser.add_argument(
        "--viz-host",
        default="127.0.0.1",
        help="Visualization HTTP bind host",
    )
    parser.add_argument(
        "--viz-port",
        type=int,
        default=8001,
        help="Visualization HTTP bind port",
    )
    parser.add_argument(
        "--runtime-dir",
        default="stream_runtime",
        help="Runtime directory for frames and MTX config",
    )
    parser.add_argument(
        "--mediamtx-bin",
        default="mediamtx",
        help="MediaMTX binary name or path",
    )
    parser.add_argument(
        "--stream-name",
        default="deepcamera",
        help="MediaMTX stream path name",
    )
    parser.add_argument(
        "--mtx-webrtc-base",
        default="http://127.0.0.1:8889",
        help="MediaMTX WebRTC HTTP base URL",
    )
    parser.add_argument(
        "--rtsp-input-url",
        default="",
        help="RTSP URL consumed by local decoder (default from stream-name)",
    )
    parser.add_argument(
        "--decoder-backend",
        default="ffmpeg",
        choices=["ffmpeg"],
        help="Decoder backend for latest frame extraction",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        default="ffmpeg",
        help="FFmpeg binary name or path for ffmpeg backend",
    )
    parser.add_argument(
        "--ffmpeg-hwaccel",
        default="auto",
        help="FFmpeg hwaccel (auto/none/cuda/d3d11va/qsv/vaapi/videotoolbox)",
    )
    parser.add_argument(
        "--ffmpeg-jpeg-q",
        type=int,
        default=4,
        help="FFmpeg MJPEG qscale (2-31, lower is better quality)",
    )
    parser.add_argument(
        "--phone-host",
        default="",
        help="Force phone access host/IP (skip auto-detection)",
    )
    parser.add_argument(
        "--https",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable HTTPS (default: on)",
    )
    parser.add_argument(
        "--tls-cert",
        default="stream_runtime/tls/cert.pem",
        help="TLS certificate path",
    )
    parser.add_argument(
        "--tls-key",
        default="stream_runtime/tls/key.pem",
        help="TLS private key path",
    )
    parser.add_argument(
        "--depth-enable",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable realtime monocular depth pipeline",
    )
    parser.add_argument(
        "--depth-target-fps",
        type=float,
        default=15.0,
        help="Depth estimation target FPS",
    )
    parser.add_argument(
        "--depth-process-width",
        type=int,
        default=640,
        help="Depth estimator processing width",
    )
    parser.add_argument(
        "--depth-colormap",
        default="turbo",
        choices=["turbo", "inferno", "jet", "viridis"],
        help="Colormap for depth acceptance rendering",
    )
    parser.add_argument(
        "--depth-overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlay metrics text on depth rendering",
    )
    parser.add_argument(
        "--depth-hwaccel",
        default="auto",
        choices=["auto", "none", "cuda", "ocl", "opencl"],
        help="Depth pipeline acceleration preference (legacy field, retained for compatibility)",
    )
    parser.add_argument(
        "--depth-mono-model-name",
        default="mono+stereo_640x192",
        choices=[
            "mono_640x192",
            "stereo_640x192",
            "mono+stereo_640x192",
            "mono_no_pt_640x192",
            "stereo_no_pt_640x192",
            "mono+stereo_no_pt_640x192",
            "mono_1024x320",
            "stereo_1024x320",
            "mono+stereo_1024x320",
        ],
        help="Monodepth2 pretrained model name",
    )
    parser.add_argument(
        "--depth-mono-force-cpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force Monodepth2 to run on CPU even when CUDA is available",
    )
    parser.add_argument(
        "--vio-ws-enable",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable VIO websocket ingest server",
    )
    parser.add_argument(
        "--vio-ws-host",
        default="0.0.0.0",
        help="VIO websocket bind host",
    )
    parser.add_argument(
        "--vio-ws-port",
        type=int,
        default=8765,
        help="VIO websocket bind port",
    )
    return parser.parse_args()


def _effective_rtsp_input_url(raw_url: str, stream_name: str) -> str:
    if raw_url:
        return raw_url
    return f"rtsp://127.0.0.1:8554/{stream_name}"


def _build_decoder(args: argparse.Namespace, rtsp_url: str, runtime_dir: Path) -> object:
    return FfmpegFrameDecoder(
        rtsp_url=rtsp_url,
        output_dir=runtime_dir,
        ffmpeg_bin=args.ffmpeg_bin,
        jpeg_quality=args.ffmpeg_jpeg_q,
        hwaccel=args.ffmpeg_hwaccel,
    )


def _build_vio_ws(
    args: argparse.Namespace,
    state: StreamState,
    tls_context: ssl.SSLContext | None,
) -> VioWebSocketServer | None:
    if not args.vio_ws_enable:
        return None
    return VioWebSocketServer(
        host=args.vio_ws_host,
        port=args.vio_ws_port,
        state=state,
        tls_context=tls_context,
    )
