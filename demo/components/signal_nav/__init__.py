"""Python wrapper for the 3D traffic-signal navigation component."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_DIST = Path(__file__).resolve().parent / "dist"
_COMPONENT = None
if (_DIST / "index.html").is_file():
    _COMPONENT = components.declare_component("signal_nav", path=str(_DIST))

SIGNAL_NAV_AVAILABLE = _COMPONENT is not None


def signal_nav(
    active: str = "overview",
    compact: bool = False,
    height: int = 400,
    theme: str = "dark",
    key: str | None = None,
) -> Any:
    """Render the signal; return a view string after a lens or pole-sign click."""
    if _COMPONENT is None:
        return None
    return _COMPONENT(
        active=active,
        compact=compact,
        height=int(height),
        theme=theme,
        default=None,
        key=key,
    )
