"""Session state helpers for the single-page Streamlit app."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import streamlit as st

from demo.config import DURATIONS, VIEWS

VIEW_KEY = "demo_view"
RUNS_KEY = "demo_runs"
LAST_REPLAY_KEY = "demo_last_replay"


def ensure_state() -> None:
    """Initialise the keys the app reads on every rerun."""
    st.session_state.setdefault(VIEW_KEY, "overview")
    st.session_state.setdefault(RUNS_KEY, [])
    st.session_state.setdefault(LAST_REPLAY_KEY, None)
    if st.session_state[VIEW_KEY] not in VIEWS:
        st.session_state[VIEW_KEY] = "overview"


def get_view() -> str:
    ensure_state()
    return str(st.session_state[VIEW_KEY])


def set_view(view: str) -> None:
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view!r}; choose from {VIEWS}")
    st.session_state[VIEW_KEY] = view


def recent_runs() -> list[dict[str, Any]]:
    ensure_state()
    return list(st.session_state[RUNS_KEY])


def add_run(summary: dict[str, Any]) -> None:
    """Keep the two most recent runs, never mixing durations."""
    ensure_state()
    duration = int(summary["duration"])
    if duration not in DURATIONS:
        raise ValueError(f"Unsupported duration {duration!r}")
    runs = [
        run
        for run in st.session_state[RUNS_KEY]
        if int(run.get("duration", duration)) == duration
    ]
    key = (
        str(summary["controller"]),
        str(summary["scenario"]),
        int(summary["seed"]),
        duration,
    )
    runs = [
        run
        for run in runs
        if (
            str(run["controller"]),
            str(run["scenario"]),
            int(run["seed"]),
            int(run["duration"]),
        )
        != key
    ]
    summary = dict(summary)
    summary.setdefault("created_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    runs.append(summary)
    st.session_state[RUNS_KEY] = runs[-2:]


def clear_runs() -> None:
    st.session_state[RUNS_KEY] = []
    st.session_state[LAST_REPLAY_KEY] = None


def store_last_replay(payload: dict[str, Any] | None) -> None:
    st.session_state[LAST_REPLAY_KEY] = payload


def last_replay() -> dict[str, Any] | None:
    ensure_state()
    value = st.session_state.get(LAST_REPLAY_KEY)
    return value if isinstance(value, dict) else None
