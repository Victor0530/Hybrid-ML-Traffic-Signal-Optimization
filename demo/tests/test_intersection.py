"""Frame/geometry helpers for the intersection player and its Plotly fallback."""

from __future__ import annotations

from demo.components.intersection import (
    build_intersection_figure,
    lanes_payload,
    phase_label,
    slim_frame,
)


def _frame() -> dict:
    return {
        "t": 42.0,
        "phase": 4,
        "time_in_phase": 7.0,
        "counts": [3, 4, 5, 6],
        "queues": [1.23456, 0, 2, 3],
        "waiting": [10.555, 0, 20, 30],
        "speeds": [9.1, 0, 8, 7],
        "arrived_total": 12,
        "departed_total": 30,
        "vehicles": [
            {"id": "v0", "x": 12.34567, "y": -1.6, "angle": 90.0, "speed": 8.123, "edge": "north_in"},
            {"id": "v1", "x": -20.98765, "y": 1.6, "angle": 270.0, "speed": 0.0, "edge": "east_in"},
            {"id": "v2", "x": 0.5, "y": 30.12345, "angle": 180.0, "speed": 5.5, "edge": "south_in"},
        ],
    }


def test_slim_frame_keeps_every_vehicle_and_rounds_coordinates():
    frame = _frame()
    slim = slim_frame(frame)
    assert len(slim["vehicles"]) == len(frame["vehicles"]) == 3
    assert slim["t"] == 42.0
    assert slim["phase"] == 4
    assert slim["arrived_total"] == 12
    first = slim["vehicles"][0]
    assert first["id"] == "v0"
    assert first["x"] == 12.35
    assert first["y"] == -1.6
    assert first["edge"] == "north_in"
    assert set(first) == {"id", "x", "y", "edge"}
    assert slim["queues"] == [1.2, 0.0, 2.0, 3.0]


def test_slim_frame_is_idempotent_for_replay_of_saved_frames():
    once = slim_frame(_frame())
    twice = slim_frame(once)
    assert once == twice


def test_slim_frame_handles_empty_frames():
    slim = slim_frame({"t": 0.0, "phase": 0})
    assert slim["vehicles"] == []
    assert slim["queues"] == []
    assert slim["arrived_total"] == 0


def test_lanes_payload_is_json_ready_and_stable():
    payload, key = lanes_payload()
    again, key_again = lanes_payload()
    assert key == key_again
    assert payload == again
    assert isinstance(payload, list)
    if payload:  # SUMO network present
        lane = payload[0]
        assert {"edge", "approach", "incoming", "shape", "width"} <= set(lane)
        assert all(isinstance(point, list) and len(point) == 2 for point in lane["shape"])


def test_fallback_figure_renders_the_vehicle_count():
    figure = build_intersection_figure(_frame())
    vehicle_points = sum(
        len(trace.x)
        for trace in figure.data
        if trace.mode == "markers" and trace.name in {"North", "East", "South", "West"}
    )
    assert vehicle_points == 3
    assert figure.layout.uirevision == "intersection"
    assert figure.layout.height == 430


def test_phase_labels_cover_the_eight_phases():
    assert phase_label(0) == "NS through"
    assert phase_label(4) == "EW through"
    assert phase_label(99) == "Phase 99"