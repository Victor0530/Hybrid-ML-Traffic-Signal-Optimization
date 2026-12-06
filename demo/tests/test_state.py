from __future__ import annotations

import pytest

from demo.state import (
    add_run,
    clear_runs,
    ensure_state,
    get_view,
    recent_runs,
    set_view,
)


@pytest.fixture(autouse=True)
def clean_state():
    clear_runs()
    set_view("overview")
    yield
    clear_runs()
    set_view("overview")


def _run(controller: str, duration: int = 300) -> dict[str, object]:
    return {
        "controller": controller,
        "scenario": "medium",
        "seed": 9001,
        "duration": duration,
        "mean_travel_time_s": 100.0,
        "mean_queue_total": 10.0,
        "mean_waiting_total": 200.0,
        "throughput_veh_per_h": 1500.0,
        "source": "live",
    }


def test_view_round_trip_and_validation():
    ensure_state()
    assert get_view() == "overview"
    set_view("forecast")
    assert get_view() == "forecast"
    with pytest.raises(ValueError, match="Unknown view"):
        set_view("not-a-view")


def test_session_keeps_two_runs():
    add_run(_run("fixed"))
    add_run(_run("rl_only"))
    assert [run["controller"] for run in recent_runs()] == ["fixed", "rl_only"]


def test_duplicate_run_is_replaced():
    add_run(_run("fixed"))
    add_run(_run("fixed"))
    assert len(recent_runs()) == 1


def test_changing_duration_starts_a_new_comparison():
    add_run(_run("fixed", 300))
    add_run(_run("rl_only", 300))
    add_run(_run("fixed", 600))
    runs = recent_runs()
    assert len(runs) == 1
    assert runs[0]["duration"] == 600
