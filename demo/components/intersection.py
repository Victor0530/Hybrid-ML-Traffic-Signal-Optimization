"""Top-down 2.5D intersection plot built from the SUMO network.

``build_intersection_figure`` is the Plotly fallback used when the committed
intersection player component is unavailable; the normal path renders frames
through ``demo.components.intersection_view`` (2D canvas, no WebGL churn).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any

import plotly.graph_objects as go

from demo.config import COLORS, NETWORK_PATH

APPROACH_COLORS = {
    "north": "#22D3EE",
    "south": "#2BD576",
    "east": "#F5A623",
    "west": "#A78BFA",
}
PHASE_LABELS = {
    0: "NS through",
    1: "NS through yellow",
    2: "NS protected left",
    3: "NS left yellow",
    4: "EW through",
    5: "EW through yellow",
    6: "EW protected left",
    7: "EW left yellow",
}


@lru_cache(maxsize=1)
def network_lanes() -> tuple[tuple[dict[str, Any], ...], tuple[float, float, float, float]]:
    """Return lane shapes and the network boundary; fail softly if SUMO is absent."""
    try:
        import sumolib

        net = sumolib.net.readNet(str(NETWORK_PATH))
    except Exception:
        return tuple(), (-500.0, -500.0, 500.0, 500.0)

    lanes: list[dict[str, Any]] = []
    for edge in net.getEdges():
        edge_id = edge.getID()
        approach = edge_id.split("_", 1)[0]
        incoming = edge_id.endswith("_in")
        for lane in edge.getLanes():
            lanes.append(
                {
                    "edge": edge_id,
                    "approach": approach,
                    "incoming": incoming,
                    "shape": tuple(lane.getShape()),
                    "width": float(lane.getWidth()),
                }
            )
    return tuple(lanes), tuple(float(value) for value in net.getBoundary())


def _approach_of(edge_id: str) -> str:
    return edge_id.split("_", 1)[0] if edge_id else ""


def _lane_trace(lane: dict[str, Any]) -> go.Scatter:
    xs = [point[0] for point in lane["shape"]]
    ys = [point[1] for point in lane["shape"]]
    color = "#263445" if lane["incoming"] else "#1a2431"
    width = 7 if lane["incoming"] else 6
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line={"color": color, "width": width},
        hoverinfo="skip",
        showlegend=False,
    )


def _centerline_trace(lane: dict[str, Any]) -> go.Scatter:
    xs = [point[0] for point in lane["shape"]]
    ys = [point[1] for point in lane["shape"]]
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line={"color": "rgba(139,152,165,0.20)", "width": 1},
        hoverinfo="skip",
        showlegend=False,
    )


def build_intersection_figure(
    frame: dict[str, Any] | None = None,
    height: int = 430,
    focus: float = 70.0,
) -> go.Figure:
    """Draw the intersection, then overlay the current vehicle positions."""
    lanes, _bounds = network_lanes()
    figure = go.Figure()
    for lane in lanes:
        figure.add_trace(_lane_trace(lane))
    for lane in lanes:
        figure.add_trace(_centerline_trace(lane))

    # The junction box makes the stop-line geometry legible on a dark surface.
    figure.add_shape(
        type="rect",
        x0=-12,
        y0=-12,
        x1=12,
        y1=12,
        line={"color": "rgba(34,211,238,0.28)", "width": 1},
        fillcolor="rgba(34,211,238,0.035)",
    )

    vehicles = list((frame or {}).get("vehicles") or [])
    if vehicles:
        by_approach: dict[str, list[dict[str, Any]]] = {}
        for vehicle in vehicles:
            approach = _approach_of(str(vehicle.get("edge", "")))
            by_approach.setdefault(approach, []).append(vehicle)
        for approach, items in by_approach.items():
            figure.add_trace(
                go.Scattergl(
                    x=[float(item["x"]) for item in items],
                    y=[float(item["y"]) for item in items],
                    mode="markers",
                    marker={
                        "size": 7,
                        "color": APPROACH_COLORS.get(approach, COLORS["muted"]),
                        "line": {"color": "rgba(10,14,20,0.8)", "width": 1},
                        "symbol": "square",
                    },
                    text=[
                        f"{item.get('id', '')}<br>{float(item.get('speed', 0)):.1f} m/s"
                        for item in items
                    ],
                    hovertemplate="%{text}<extra></extra>",
                    name=approach.title(),
                    showlegend=False,
                )
            )

    figure.update_xaxes(
        range=[-focus, focus],
        visible=False,
        fixedrange=True,
        constrain="domain",
    )
    figure.update_yaxes(
        range=[-focus, focus],
        visible=False,
        fixedrange=True,
        scaleanchor="x",
        scaleratio=1,
        constrain="domain",
    )
    figure.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d151f",
        hovermode="closest",
        showlegend=False,
        uirevision="intersection",
    )
    return figure


def phase_label(phase: int) -> str:
    return PHASE_LABELS.get(int(phase), f"Phase {int(phase)}")


def slim_frame(frame: dict[str, Any]) -> dict[str, Any]:
    """Compact per-second frame for the player component and session storage.

    Keeps exactly what the canvas and the live cards need; coordinates are
    rounded so a 300-frame replay stays small enough to ship as one argument.
    """
    vehicles = [
        {
            "id": str(vehicle.get("id", "")),
            "x": round(float(vehicle.get("x", 0.0)), 2),
            "y": round(float(vehicle.get("y", 0.0)), 2),
            "edge": str(vehicle.get("edge", "")),
        }
        for vehicle in (frame.get("vehicles") or [])
    ]
    return {
        "t": float(frame.get("t", 0.0)),
        "phase": int(frame.get("phase", 0)),
        "queues": [round(float(value), 1) for value in (frame.get("queues") or [])],
        "waiting": [round(float(value), 1) for value in (frame.get("waiting") or [])],
        "arrived_total": int(frame.get("arrived_total", 0)),
        "vehicles": vehicles,
    }


@lru_cache(maxsize=1)
def lanes_payload() -> tuple[list[dict[str, Any]], str]:
    """JSON-ready lane geometry plus a stable cache key for the component."""
    lanes, _bounds = network_lanes()
    payload = [
        {
            "edge": lane["edge"],
            "approach": lane["approach"],
            "incoming": bool(lane["incoming"]),
            "shape": [[float(x), float(y)] for x, y in lane["shape"]],
            "width": float(lane["width"]),
        }
        for lane in lanes
    ]
    key = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return payload, key
