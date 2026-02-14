# Project Overview

## Purpose
- Build DEEPCAMERA end-to-end local stream ingestion, decoding, depth analysis, and visualization.

## Tech Stack
- Python
- OpenCV (geometry / optical flow / rendering)
- FFmpeg + MediaMTX (stream decode and relay)
- plyfile (GPLv3, binary PLY point-cloud write)
- PyTorch + torchvision (Monodepth2 depth inference)

## Repository Layout
- `AGENTS.md`: local agent instructions.
- `main.py`: project entrypoint.
- `stream/`: stream/bootstrap/network/server modules.
- `analysis/decoder/`: decoder backends.
- `analysis/depth/`: realtime depth service (Monodepth2 inference engine + legacy DfM modules).
- `analysis/depth/map/`: relative inverse-depth to 3D point-cloud persistence.
- `analysis/depth/map/tool/`: local WebGL3D point-cloud inspector with frame selection.
- `visualization/`: dashboard server and render loaders.
- `stream/vio.py` + `stream/vio_ws.py`: mobile VIO model/buffer and websocket ingest.

## Build and Run
- Run entrypoint: `python main.py`
- Recommended: `python main.py --ffmpeg-hwaccel auto --depth-enable --depth-target-fps 15 --vio-ws-enable --vio-ws-port 8765`

## Constraints
- Keep each file under 300 lines.
- Keep each function single-purpose.
- Prefer GPU-accelerated decode path when available.
- Monodepth2 model code/weights are non-commercial use only (see Niantic Monodepth2 license).

## Current Priorities
- Keep `main.py` as single entrypoint.
- Maintain stable WebRTC ingest + RTSP decode.
- Keep Monodepth2 realtime path low-latency via in-memory frame callbacks.
- Provide visualization acceptance output without adding new depth APIs.
- Ingest phone VIO via websocket stream for future depth acceleration and frame/VIO sync.
- Persist depth frames to relative-scale point clouds at `stream_runtime/pointcloud`.
- Provide local WebGL point-cloud browsing for all frames and per-frame inspection.
- Transform point clouds from camera coordinates to VIO-derived world coordinates when pose is available.
- Preserve every processed depth frame for point-cloud persistence (no confidence/degraded frame skipping).
- Keep only the most recent point-cloud `PLY+JSON` pair by clearing previous records on each write.
- Keep VIO ingest WS-first with auto-reconnect; use HTTP `/api/vio` only as temporary fallback.
