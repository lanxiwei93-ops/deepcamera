"""Monodepth2 pretrained model download and extraction.

Downloads official Niantic pretrained weights (non-commercial license).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request
import zipfile


MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "mono_640x192": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono_640x192.zip",
        "a964b8356e08a02d009609d9e3928f7c",
    ),
    "stereo_640x192": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/stereo_640x192.zip",
        "3dfb76bcff0786e4ec07ac00f658dd07",
    ),
    "mono+stereo_640x192": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono%2Bstereo_640x192.zip",
        "c024d69012485ed05d7eaa9617a96b81",
    ),
    "mono_no_pt_640x192": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono_no_pt_640x192.zip",
        "9c2f071e35027c895a4728358ffc913a",
    ),
    "stereo_no_pt_640x192": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/stereo_no_pt_640x192.zip",
        "41ec2de112905f85541ac33a854742d1",
    ),
    "mono+stereo_no_pt_640x192": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono%2Bstereo_no_pt_640x192.zip",
        "46c3b824f541d143a45c37df65fbab0a",
    ),
    "mono_1024x320": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono_1024x320.zip",
        "0ab0766efdfeea89a0d9ea8ba90e1e63",
    ),
    "stereo_1024x320": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/stereo_1024x320.zip",
        "afc2f2126d70cf3fdf26b550898b501a",
    ),
    "mono+stereo_1024x320": (
        "https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono%2Bstereo_1024x320.zip",
        "cdc5fc9b23513c07d5b19235d9ef08f7",
    ),
}


def ensure_model(model_name: str, models_dir: Path) -> Path:
    """Return local model folder, downloading it when missing."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model name: {model_name}")
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / model_name
    if _has_required_weights(target):
        return target
    url, checksum = MODEL_REGISTRY[model_name]
    zip_path = models_dir / f"{model_name}.zip"
    if not _matches_md5(zip_path, checksum):
        _download_zip(url, zip_path)
    if not _matches_md5(zip_path, checksum):
        raise RuntimeError(f"Downloaded file checksum mismatch: {zip_path}")
    _extract_zip(zip_path, target)
    if not _has_required_weights(target):
        raise RuntimeError(f"Model weights missing after extract: {target}")
    return target


def _has_required_weights(model_dir: Path) -> bool:
    return _find_weight(model_dir, "encoder.pth") is not None and _find_weight(model_dir, "depth.pth") is not None


def _find_weight(model_dir: Path, file_name: str) -> Path | None:
    direct = model_dir / file_name
    if direct.exists():
        return direct
    nested = list(model_dir.rglob(file_name))
    if not nested:
        return None
    nested.sort(key=lambda p: len(p.parts))
    return nested[0]


def resolve_weight_paths(model_dir: Path) -> tuple[Path, Path]:
    """Resolve encoder and decoder paths from extracted model folder."""
    encoder = _find_weight(model_dir, "encoder.pth")
    depth = _find_weight(model_dir, "depth.pth")
    if encoder is None or depth is None:
        raise FileNotFoundError(f"encoder.pth/depth.pth not found in {model_dir}")
    return encoder, depth


def _download_zip(url: str, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(path)


def _extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)


def _matches_md5(path: Path, expected: str) -> bool:
    if not path.exists():
        return False
    hasher = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    digest = hasher.hexdigest()
    return digest == expected
