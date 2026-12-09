"""Live SUMO run and replay view.

Architecture (steady, no per-frame element replacement):

- One episode runs at a time in a worker thread; it only appends slim frames
  to a plain job dict and never calls Streamlit APIs.
- A ``st.fragment(run_every=1.0)`` pushes the latest frame to the intersection
  player component about once per second. The component keeps one persistent
  iframe and interpolates vehicle motion client-side, so nothing flashes and
  no extra WebGL contexts are created while the 3D signal is on screen.
- Live runs and replays share one completion path: the same final metric
  cards and the same "This session" table.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

import streamlit as st

from demo.components.intersection import (
    build_intersection_figure,
    lanes_payload,
    phase_label,
    slim_frame,
)
from demo.components.intersection_view import (
    INTERSECTION_VIEW_AVAILABLE,
    PLAYER_HEIGHT,
    intersection_view,
)
from demo.config import (
    CONTROLLERS,
    CONTROLLER_ORDER,
    DURATIONS,
    DEMO_SEEDS,
    REPLAY_COVERAGE_NOTE,
    SCENARIOS,
)
from demo.data import load_replay, replay_available, replay_missing_reason
from demo.runner import DemoRunner
from demo.state import (
    add_run,
    clear_runs,
    last_replay,
    recent_runs,
    store_last_replay,
)
from demo.theme import badge, html_table

JOB_KEY = "demo_job"
# Server -> browser updates are capped at ~1 Hz; the player interpolates
# between frames so motion stays smooth without element churn.
LIVE_UPDATE_SECONDS = 1.0
# Replay pacing: simulated seconds per wall second (300 s plays in ~15 s).
REPLAY_SPEED = 20.0
# TraCI's default connection is process-global: one live episode at a time.
_RUN_LOCK = threading.Lock()


def _controller_label(key: str) -> str:
    return CONTROLLERS[key].one_line_label


def _current_job() -> dict[str, Any] | None:
    job = st.session_state.get(JOB_KEY)
    return job if isinstance(job, dict) else None


def _spawn_worker(target: Any) -> None:
    """Start the episode worker (tests replace this with an inline call)."""
    threading.Thread(target=target, daemon=True).start()


def _pace(seconds: float) -> None:
    """Replay pacing sleep (tests replace this with a no-op)."""
    time.sleep(seconds)


def _live_worker(job: dict[str, Any]) -> None:
    """Run one SUMO episode; only mutate the plain job dict, never st.*."""
    try:
        with _RUN_LOCK:
            runner = DemoRunner(
                controller=job["controller"],
                scenario=job["scenario"],
                seed=job["seed"],
                duration=job["duration"],
            )
            summary = runner.run(lambda frame: job["frames"].append(slim_frame(frame)))
        job["summary"] = summary
        job["status"] = "done"
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        job["error"] = str(exc)
        job["status"] = "failed"


def _replay_worker(job: dict[str, Any]) -> None:
    """Walk a recorded frame sequence at REPLAY_SPEED; same job contract."""
    try:
        delay = 1.0 / REPLAY_SPEED
        for frame in job["_payload_frames"]:
            job["frames"].append(slim_frame(frame))
            _pace(delay)
        job["summary"] = dict(job["_payload_summary"])
        job["status"] = "done"
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        job["error"] = str(exc)
        job["status"] = "failed"


def _start_live(controller: str, scenario: str, seed: int, duration: int) -> None:
    spec = CONTROLLERS[controller]
    job: dict[str, Any] = {
        "kind": "live",
        "id": uuid.uuid4().hex,
        "controller": controller,
        "label": spec.label,
        "scenario": scenario,
        "seed": seed,
        "duration": duration,
        "status": "running",
        "frames": [],
        "summary": None,
        "error": None,
        "finalized": False,
    }
    st.session_state[JOB_KEY] = job
    _spawn_worker(lambda: _live_worker(job))
    st.rerun()


def _start_replay(payload: dict[str, Any]) -> None:
    controller = str(payload.get("controller", "fixed"))
    spec = CONTROLLERS.get(controller, CONTROLLERS["fixed"])
    # Curated recordings may predate a display-name change (for example the
    # RL-only replay says "RL only"); the live UI always uses the current label.
    label = (
        spec.label
        if controller in CONTROLLERS
        else str(payload.get("label", controller))
    )
    job: dict[str, Any] = {
        "kind": "replay",
        "id": uuid.uuid4().hex,
        "controller": controller,
        "label": label,
        "scenario": str(payload.get("scenario", "medium")),
        "seed": int(payload.get("seed", 9001)),
        "duration": int(payload.get("duration", 300)),
        "status": "running",
        "frames": [],
        "summary": None,
        "error": None,
        "finalized": False,
        "_payload_frames": list(payload.get("frames") or []),
        "_payload_summary": dict(payload.get("summary") or {}),
    }
    st.session_state[JOB_KEY] = job
    _spawn_worker(lambda: _replay_worker(job))
    st.rerun()


def _finalize_job(job: dict[str, Any]) -> None:
    """One shared completion step for live runs and replays (main thread)."""
    if job.get("finalized"):
        return
    summary = dict(job.get("summary") or {})
    if job.get("status") != "done" or not summary:
        # Failed or empty episodes are shown as errors, never stored as a
        # replay or added to the session comparison.
        job["finalized"] = True
        return
    # A replay is a replay, even when its payload originated from a live run.
    source = "replay" if job["kind"] == "replay" else "live"
    summary["source"] = source
    add_run(summary)
    store_last_replay(
        {
            "controller": job["controller"],
            "label": job["label"],
            "scenario": job["scenario"],
            "seed": job["seed"],
            "duration": job["duration"],
            "frames": job["frames"],
            "summary": job.get("summary"),
            "source": source,
        }
    )
    job["finalized"] = True


def _job_caption(job: dict[str, Any]) -> str:
    return (
        f'{job["label"]} · {job["scenario"]} · seed {job["seed"]} · '
        f'{job["duration"]} s'
    )


def _render_player_fallback(
    job: dict[str, Any], frame: dict[str, Any] | None, *, still: bool
) -> None:
    """Plotly path used only when the player component build is missing.

    Updates still arrive at ~1 Hz from the fragment; the fixed-height
    container and stable uirevision keep the layout from reflowing.
    """
    kind = "replay" if job["kind"] == "replay" else "live"
    st.markdown(
        f'{badge(kind, kind)} <span class="small">{_job_caption(job)}</span>',
        unsafe_allow_html=True,
    )
    with st.container(height=480):
        st.plotly_chart(
            build_intersection_figure(frame, height=450),
            width="stretch",
            config={"displayModeBar": False},
            key="live_fallback_chart",
        )
    if still:
        return
    queues = (frame or {}).get("queues") or [0, 0, 0, 0]
    waiting = (frame or {}).get("waiting") or [0, 0, 0, 0]
    arrived = float((frame or {}).get("arrived_total", 0))
    clock = max(float((frame or {}).get("t", 0.0)), 0.0)
    cols = st.columns(4)
    cols[0].metric("Queue now", f"{sum(queues):.0f} veh")
    cols[1].metric("Waiting now", f"{sum(waiting):.0f} s")
    cols[2].metric(
        "Throughput so far", f"{arrived / max(clock, 1.0) * 3600.0:.0f} veh/h"
    )
    cols[3].metric("Clock", f"{clock:.0f} s")
    vehicles = (frame or {}).get("vehicles") or []
    st.markdown(
        f'<span class="small">{phase_label(int((frame or {}).get("phase", 0)))} · '
        f"{len(vehicles)} vehicles on the network</span>",
        unsafe_allow_html=True,
    )


def _render_player(
    job: dict[str, Any], frame: dict[str, Any] | None, *, still: bool = False
) -> None:
    if INTERSECTION_VIEW_AVAILABLE:
        lanes, lanes_key = lanes_payload()
        intersection_view(
            lanes,
            lanes_key,
            mode="still" if still else "live",
            frame=frame,
            job_id=job["id"],
            badge="replay" if job["kind"] == "replay" else "live",
            caption=_job_caption(job),
            duration=job["duration"],
            height=PLAYER_HEIGHT,
            key="intersection_player",
        )
    else:
        _render_player_fallback(job, frame, still=still)


def _final_summary(summary: dict[str, Any]) -> None:
    """The single final-run card path shared by live runs and replays."""
    cols = st.columns(4)
    cols[0].metric(
        "Travel time", f"{float(summary.get('mean_travel_time_s') or 0):.1f} s"
    )
    cols[1].metric("Queue", f"{float(summary.get('mean_queue_total') or 0):.2f} veh")
    cols[2].metric(
        "Waiting", f"{float(summary.get('mean_waiting_total') or 0):.1f} s"
    )
    cols[3].metric(
        "Throughput", f"{float(summary.get('throughput_veh_per_h') or 0):.0f} veh/h"
    )


def _render_final_stage(job: dict[str, Any]) -> None:
    if job["status"] == "failed":
        st.error(f'Live run failed: {job.get("error")}')
        st.info(
            "A recorded replay is still available without SUMO: pick a recorded "
            "combination and press Replay selected."
        )
        return
    frame = job["frames"][-1] if job["frames"] else None
    _render_player(job, frame, still=True)
    summary = job.get("summary") or {}
    _final_summary(summary)
    source = "recorded replay" if job["kind"] == "replay" else "live episode"
    st.success(
        f'{job["label"]} finished ({source}): '
        f'{float(summary.get("mean_travel_time_s") or 0):.1f} s mean travel, '
        f'{float(summary.get("mean_queue_total") or 0):.2f} mean queue.'
    )


def _running_stage() -> None:
    """Fragment body: runs about once per second while an episode is active."""
    job = _current_job()
    if job is None:
        return
    if job["status"] != "running":
        # Full app rerun: the main script finalizes and renders the final stage.
        st.rerun()
    frame = job["frames"][-1] if job["frames"] else None
    _render_player(job, frame)


def _comparison_table() -> None:
    runs = recent_runs()
    st.markdown("### This session")
    if not runs:
        st.caption(
            "No runs yet. Run a controller, then run fixed time with the same "
            "scenario, seed and duration to see the delta."
        )
        return
    rows = []
    for run in runs:
        rows.append(
            [
                CONTROLLERS[str(run["controller"])].short_label,
                run["scenario"],
                run["seed"],
                f'{run["duration"]} s',
                f'{float(run["mean_travel_time_s"]):.2f}',
                f'{float(run["mean_queue_total"]):.2f}',
                f'{float(run["mean_waiting_total"]):.1f}',
                f'{float(run["throughput_veh_per_h"]):.0f}',
                run.get("source", "live"),
            ]
        )
    st.markdown(
        html_table(
            [
                "Controller",
                "Scenario",
                "Seed",
                "Duration",
                "Travel (s)",
                "Queue",
                "Waiting (s)",
                "Throughput",
                "Source",
            ],
            rows,
            numeric_from=4,
            text_columns=(8,),
        ),
        unsafe_allow_html=True,
    )

    fixed = next((run for run in runs if run["controller"] == "fixed"), None)
    current = next((run for run in reversed(runs) if run["controller"] != "fixed"), None)
    if (
        fixed
        and current
        and fixed["scenario"] == current["scenario"]
        and fixed["seed"] == current["seed"]
        and fixed["duration"] == current["duration"]
    ):
        travel_delta = float(current["mean_travel_time_s"]) - float(fixed["mean_travel_time_s"])
        queue_delta = float(current["mean_queue_total"]) - float(fixed["mean_queue_total"])
        st.markdown(
            f'**{CONTROLLERS[str(current["controller"])].short_label} vs fixed on this episode:** '
            f"travel {travel_delta:+.2f} s, queue {queue_delta:+.2f} vehicles. "
            "One demo episode is illustrative; the official 20-cell comparison is in Results."
        )


def render() -> None:
    if not CONTROLLERS["fixed"].available():
        st.error("Demo configuration is unavailable.")
        return

    st.markdown(
        f"{badge('illustrative demo', 'live')} "
        '<span class="small">Live episodes use fresh seeds 9001–9004, never the '
        "reserved held-out seeds 7000–7003. One episode is not a statistical result."
        "</span>",
        unsafe_allow_html=True,
    )

    job = _current_job()
    running = job is not None and job["status"] == "running"
    if job is not None and not running:
        # Finalize before the widgets render so "Replay last" and the session
        # table reflect the episode that just finished.
        _finalize_job(job)

    with st.container(key="live_selectors"):
        c1, c2, c3, c4 = st.columns(4)
        controller = c1.selectbox(
            "Controller",
            options=CONTROLLER_ORDER,
            index=CONTROLLER_ORDER.index("hybrid"),
            format_func=_controller_label,
            key="live_controller",
        )
        scenario = c2.selectbox(
            "Scenario",
            options=SCENARIOS,
            index=SCENARIOS.index("medium"),
            key="live_scenario",
        )
        seed = c3.selectbox(
            "Demo seed",
            options=DEMO_SEEDS,
            key="live_seed",
        )
        duration = c4.selectbox(
            "Duration",
            options=DURATIONS,
            index=DURATIONS.index(300),
            format_func=lambda value: f"{value} s",
            key="live_duration",
        )

    selected = CONTROLLERS[controller]
    readiness = "ready" if selected.available() else "checkpoint missing"
    subtitle = (
        f'<div class="small">{selected.subtitle}</div>' if selected.subtitle else ""
    )
    st.markdown(
        f"<div><strong>{selected.label}</strong>{subtitle}"
        f'<div class="small">{selected.description} {readiness.capitalize()}.</div></div>',
        unsafe_allow_html=True,
    )

    warning_slot = st.empty()
    if scenario != "medium" and controller in {"rl_only", "hybrid"}:
        with warning_slot:
            st.warning(
                "RL-only and hybrid were trained on the medium scenario. "
                "This run is off-distribution and is not evidence of generalisation."
            )

    replay_ok = replay_available(controller, scenario, seed, duration)
    last = last_replay()
    with st.container(key="live_actions"):
        a1, a2, a3, a4 = st.columns(4)
        run_clicked = a1.button(
            "Run live",
            type="primary",
            width="stretch",
            disabled=running or not selected.available(),
            key="run_live",
            help="Run one fresh SUMO episode with the selected combination.",
        )
        replay_clicked = a2.button(
            "Replay selected",
            width="stretch",
            disabled=running or not replay_ok,
            key="replay_selected",
            help=(
                "Play the saved recording of exactly this combination, without "
                "SUMO."
                if replay_ok
                else replay_missing_reason(controller, scenario, seed, duration)
            ),
        )
        last_clicked = a3.button(
            "Replay last",
            width="stretch",
            disabled=running or last is None,
            key="replay_last",
            help=(
                "Replay the most recent finished episode (live or recorded), "
                "regardless of the selectors above."
                if last is not None
                else "Nothing to replay yet — finish a live run or a replay first."
            ),
        )
        clear_clicked = a4.button(
            "Clear session",
            width="stretch",
            disabled=running,
            key="clear_session",
            help="Forget this session's runs and the last replay.",
        )

    if replay_ok:
        st.caption(
            "Replay selected plays the recording for this exact combination. "
            f"{REPLAY_COVERAGE_NOTE}"
        )
    else:
        st.caption(replay_missing_reason(controller, scenario, seed, duration))

    readiness_slot = st.empty()
    if not selected.available():
        with readiness_slot:
            st.info(
                "Live mode needs the curated checkpoints under `demo/assets/checkpoints/`. "
                "Run `python -m demo.build_assets` locally, or use a recorded replay."
            )

    status_slot = st.empty()
    if running:
        with status_slot:
            st.caption(
                f'Episode running: {_job_caption(job)} — controls unlock when it '
                "finishes. The picture below updates about once per second."
            )

    if clear_clicked:
        clear_runs()
        st.session_state.pop(JOB_KEY, None)
        st.rerun()
    if run_clicked:
        _start_live(controller, scenario, seed, duration)
    elif replay_clicked:
        payload = load_replay(controller, scenario, seed, duration)
        if payload is None:
            st.warning("No replay file exists for that controller/scenario/seed/duration.")
        else:
            _start_replay(payload)
    elif last_clicked:
        payload = last_replay()
        if payload is not None:
            _start_replay(payload)

    job = _current_job()
    if running:
        st.fragment(run_every=LIVE_UPDATE_SECONDS)(_running_stage)()
    elif job is not None:
        _finalize_job(job)
        _render_final_stage(job)

    _comparison_table()

    with st.expander("What the live view is showing"):
        st.markdown(
            "- **Top row:** controller, scenario, demo seed and duration. The line "
            "under it describes the selected controller; the buttons run a fresh "
            "episode, replay the selected combination, replay the last finished "
            "episode, or clear the session.\n"
            "- **Below the buttons:** the intersection, drawn from SUMO lane "
            "geometry with vehicles coloured by approach, plus queue-now, "
            "waiting-now, throughput-so-far and simulation-clock cards. Server "
            "updates arrive about once per second; the player interpolates "
            "between them so motion stays steady.\n"
            "- **When the episode finishes:** the same player freezes on the last "
            "frame and the final travel/queue/waiting/throughput cards appear, "
            "computed by the project's shared `aggregate_traffic_metrics` "
            "definition. Live runs and replays use this one completion path.\n"
            "- **This session:** the last two finished episodes (live or replay) "
            "and the delta versus fixed time on the same scenario, seed and "
            "duration.\n"
            "- **A replay** is a saved frame sequence, not a fresh SUMO run. "
            "The demo ships replays because cloud containers may not have SUMO."
        )