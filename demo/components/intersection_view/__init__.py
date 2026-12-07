"""Python wrapper for the steady 2.5D intersection player component.

The component is a display surface: it renders lane geometry plus the latest
vehicle frame on a 2D canvas and interpolates between the ~1 Hz server updates.
It creates no WebGL context, so live runs cannot starve the 3D signal's context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_DIST = Path(__file__).resolve().parent / "dist"
_COMPONENT = None
if (_DIST / "index.html").is_file():
    _COMPONENT = components.declare_component("intersection_view", path=str(_DIST))

INTERSECTION_VIEW_AVAILABLE = _COMPONENT is not None

PLAYER_HEIGHT = 620


def intersection_view(
    lanes: list[dict[str, Any]],
    lanes_key: str,
    *,
    mode: str = "live",
    frame: dict[str, Any] | None = None,
    job_id: str = "",
    badge: str = "live",
    caption: str = "",
    duration: int = 300,
    height: int = PLAYER_HEIGHT,
    focus: float = 70.0,
    key: str | None = None,
) -> Any:
    """Render the intersection player; it never returns a value."""
    if _COMPONENT is None:
        return None
    return _COMPONENT(
        lanes=lanes,
        lanes_key=lanes_key,
        mode=mode,
        frame=frame,
        job_id=job_id,
        badge=badge,
        caption=caption,
        duration=int(duration),
        height=int(height),
        focus=float(focus),
        default=None,
        key=key,
    )