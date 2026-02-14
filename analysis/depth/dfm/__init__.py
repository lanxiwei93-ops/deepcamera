"""Depth-from-motion modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from analysis.depth.dfm.config import DepthConfig
    from analysis.depth.dfm.engine import DfmEngine
    from analysis.depth.dfm.types import DepthArtifacts, DepthFrame, FramePacket


def __getattr__(name: str):
    if name == "DepthConfig":
        from analysis.depth.dfm.config import DepthConfig
        return DepthConfig
    if name == "DfmEngine":
        from analysis.depth.dfm.engine import DfmEngine
        return DfmEngine
    if name == "DepthArtifacts":
        from analysis.depth.dfm.types import DepthArtifacts
        return DepthArtifacts
    if name == "DepthFrame":
        from analysis.depth.dfm.types import DepthFrame
        return DepthFrame
    if name == "FramePacket":
        from analysis.depth.dfm.types import FramePacket
        return FramePacket
    raise AttributeError(name)


__all__ = ["DepthConfig", "DfmEngine", "DepthArtifacts", "DepthFrame", "FramePacket"]
