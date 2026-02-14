"""Depth analysis package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from analysis.depth.service import DepthService


def __getattr__(name: str):
    if name == "DepthService":
        from analysis.depth.service import DepthService
        return DepthService
    raise AttributeError(name)


__all__ = ["DepthService"]
