"""Live SUMO run and replay view."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import streamlit as st

from demo.components.intersection import build_intersection_figure, phase_label
from demo.config import (
    CONTROLLERS,
    CONTROLLER_ORDER,
    DURATIONS,
    DEMO_SEEDS,
    SCENARIOS,
)
from demo.data import load_replay, replay_available
from demo.runner import DemoRunner
from demo.state import (
    add_run,
    clear_runs,
    last_replay,
    recent_runs,
    store_last_replay,
)
from demo.theme import badge


def _controller_label(key: str) -> str:
    return CONTROLLERS[key].label


def _run_live(
    controller: str,
    scenario: str,
    seed: int,
    duration: int,
) -> None:
    spec = CONTROLLERS[controller]
    if not spec.available():
        st.error(
            f"{spec.label} needs `demo/assets/checkpoints/`. "
            "Run `python -m demo.build_assets` or use a replay."
        )
        return

    progress = st.progress(0.0, text="Starting SUMO…")
    chart_slot = st.empty()
    metric_slots = [st.empty() for _ in range(4)]
    phase_slot = st.empty()
    frames: list[dict[str, Any]] = []
    last_paint = 0.0

    def on_frame(frame: dict[str, Any]) -> None:
        nonlocal last_paint
        frames.append(frame)
        now = time.monotonic()
        if now - last_paint < 0.45:
            return
        last_paint = now
        progress.progress(
            min(float(frame.get("t", 0.0)) / max(duration, 1), 1.0),
            text=f"SUMO t={float(frame.get('t', 0.0)):.0f}s / {duration}s",
        )
        chart_slot.plotly_chart(
            build_intersection_figure(frame),
            width="stretch",
            config={"displayModeBar": False},
        )
        queues = frame.get("queues") or [0, 0, 0, 0]
        waiting = frame.get("waiting") or [0, 0, 0, 0]
        arrived = float(frame.get("arrived_total", 0))
        simulation_time = max(float(frame.get("t", 1.0)), 1.0)
        metric_slots[0].metric("Queue now", f"{sum(queues):.0f} veh")
        metric_slots[1].metric("Waiting now", f"{sum(waiting):.0f} s")
        metric_slots[2].metric(
            "Throughput so far",
            f"{arrived / simulation_time * 3600.0:.0f} veh/h",
        )
        metric_slots[3].metric("Clock", f"{simulation_time:.0f} s")
        phase_slot.markdown(
            f'<span class="small">{badge("live", "live")} '
            f"{phase_label(int(frame.get('phase', 0)))} · "
            f"{len(frame.get('vehicles') or [])} vehicles on the network</span>",
            unsafe_allow_html=True,
        )
        time.sleep(0.01)

    runner = DemoRunner(
        controller=controller,
        scenario=scenario,
        seed=seed,
        duration=duration,
    )
    try:
        summary = runner.run(on_frame)
    except Exception as exc:  # noqa: BLE001 - show the failure in the UI
        progress.empty()
        st.error(f"Live run failed: {exc}")
        st.info("A recorded replay is still available below, without SUMO.")
        return

    progress.progress(1.0, text="Episode complete")
    add_run(summary)
    store_last_replay(
        {
            "controller": controller,
            "label": spec.label,
            "scenario": scenario,
            "seed": seed,
            "duration": duration,
            "frames": frames,
            "summary": summary,
            "source": "live",
        }
    )
    st.success(
        f"{spec.label} finished: {float(summary['mean_travel_time_s']):.1f} s mean travel, "
        f"{float(summary['mean_queue_total']):.2f} mean queue."
    )
    st.rerun()


def _play_payload(payload: dict[str, Any]) -> None:
    frames = list(payload.get("frames") or [])
    if not frames:
        st.warning("This replay has no frames.")
        return
    summary = dict(payload.get("summary") or {})
    controller = str(payload.get("controller", "unknown"))
    label = str(payload.get("label", CONTROLLERS.get(controller, CONTROLLERS["fixed"]).label))
    scenario = str(payload.get("scenario", "medium"))
    seed = int(payload.get("seed", 9001))
    duration = int(payload.get("duration", 300))

    st.markdown(
        f'{badge("replay", "replay")} <span class="small">{label} · {scenario} · '
        f"seed {seed} · {duration}s. Replay is a saved recording; it does not "
        "launch SUMO.</span>",
        unsafe_allow_html=True,
    )
    progress = st.progress(0.0)
    chart_slot = st.empty()
    metric_slots = [st.empty() for _ in range(4)]
    phase_slot = st.empty()

    for index, frame in enumerate(frames):
        if index % 2 == 0 or index == len(frames) - 1:
            chart_slot.plotly_chart(
                build_intersection_figure(frame),
                width="stretch",
                config={"displayModeBar": False},
            )
            queues = frame.get("queues") or [0, 0, 0, 0]
            waiting = frame.get("waiting") or [0, 0, 0, 0]
            metric_slots[0].metric("Queue", f"{sum(queues):.0f} veh")
            metric_slots[1].metric("Waiting", f"{sum(waiting):.0f} s")
            metric_slots[2].metric(
                "Clock", f"{float(frame.get('t', 0)):.0f} s"
            )
            metric_slots[3].metric(
                "Vehicles", f"{len(frame.get('vehicles') or [])}"
            )
            phase_slot.markdown(
                f'<span class="small">{phase_label(int(frame.get("phase", 0)))} · '
                f"{len(frame.get('vehicles') or [])} on the network</span>",
                unsafe_allow_html=True,
            )
        progress.progress(
            min((index + 1) / len(frames), 1.0),
            text=f"Replay {index + 1}/{len(frames)}",
        )
        time.sleep(0.025)

    progress.progress(1.0, text="Replay complete")
    if summary:
        cols = st.columns(4)
        cols[0].metric("Travel time", f"{float(summary.get('mean_travel_time_s', 0)):.1f} s")
        cols[1].metric("Queue", f"{float(summary.get('mean_queue_total', 0)):.2f} veh")
        cols[2].metric("Waiting", f"{float(summary.get('mean_waiting_total', 0)):.1f} s")
        cols[3].metric(
            "Throughput",
            f"{float(summary.get('throughput_veh_per_h', 0)):.0f} veh/h",
        )


def _comparison_table() -> None:
    runs = recent_runs()
    st.markdown("### This session")
    if not runs:
        st.caption(
            "No runs yet. Run a controller below, then run fixed time with the same "
            "scenario, seed and duration to see the delta."
        )
        return
    rows = []
    for run in runs:
        rows.append(
            {
                "Controller": CONTROLLERS[str(run["controller"])].short_label,
                "Scenario": run["scenario"],
                "Seed": run["seed"],
                "Duration": f"{run['duration']} s",
                "Travel (s)": round(float(run["mean_travel_time_s"]), 2),
                "Queue": round(float(run["mean_queue_total"]), 2),
                "Waiting (s)": round(float(run["mean_waiting_total"]), 1),
                "Throughput": round(float(run["throughput_veh_per_h"]), 0),
                "Source": run.get("source", "live"),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    fixed = next((run for run in runs if run["controller"] == "fixed"), None)
    current = next((run for run in reversed(runs) if run["controller"] != "fixed"), None)
    if fixed and current and fixed["scenario"] == current["scenario"] and fixed["seed"] == current["seed"]:
        travel_delta = float(current["mean_travel_time_s"]) - float(fixed["mean_travel_time_s"])
        queue_delta = float(current["mean_queue_total"]) - float(fixed["mean_queue_total"])
        st.markdown(
            f"**{CONTROLLERS[str(current['controller'])].short_label} vs fixed on this episode:** "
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
        "reserved held-out seeds 6000–6003. One episode is not a statistical result."
        "</span>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.0, 1.2])
    with left:
        controller = st.selectbox(
            "Controller",
            options=CONTROLLER_ORDER,
            index=CONTROLLER_ORDER.index("hybrid"),
            format_func=_controller_label,
            key="live_controller",
        )
        scenario = st.selectbox(
            "Scenario",
            options=SCENARIOS,
            index=SCENARIOS.index("medium"),
            key="live_scenario",
        )
        seed = st.selectbox(
            "Demo seed",
            options=DEMO_SEEDS,
            key="live_seed",
        )
        duration = st.selectbox(
            "Duration",
            options=DURATIONS,
            index=DURATIONS.index(300),
            format_func=lambda value: f"{value} s",
            key="live_duration",
        )
    with right:
        selected = CONTROLLERS[controller]
        readiness = "ready" if selected.available() else "checkpoint missing"
        st.markdown(
            '<div class="panel">'
            f"<h4>{selected.label}</h4>"
            f'<div class="small">{selected.description}</div>'
            f'<div class="small" style="margin-top:0.5rem;">State: '
            f"{selected.state or '—'} · {readiness}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        if scenario != "medium" and controller in {"rl_only", "hybrid"}:
            st.warning(
                "RL-only and hybrid were trained on the medium scenario. "
                "This run is off-distribution and is not evidence of generalisation."
            )

    actions = st.columns([1.1, 1.1, 0.9, 2.2])
    with actions[0]:
        run_clicked = st.button(
            "Run live",
            type="primary",
            width="stretch",
            disabled=not CONTROLLERS[controller].available(),
            key="run_live",
        )
    with actions[1]:
        replay_clicked = st.button(
            "Replay demo",
            width="stretch",
            disabled=not replay_available(controller, scenario, seed, duration),
            key="replay_demo",
        )
    with actions[2]:
        last_clicked = st.button(
            "Replay last",
            width="stretch",
            disabled=last_replay() is None,
            key="replay_last",
        )
    with actions[3]:
        if st.button("Clear session", width="stretch", key="clear_session"):
            clear_runs()
            st.rerun()

    if not CONTROLLERS[controller].available():
        st.info(
            "Live mode needs the curated checkpoints under `demo/assets/checkpoints/`. "
            "Run `python -m demo.build_assets` locally, or use a recorded replay."
        )

    if run_clicked:
        _run_live(controller, scenario, seed, duration)
    elif replay_clicked:
        payload = load_replay(controller, scenario, seed, duration)
        if payload is None:
            st.warning("No replay file exists for that controller/scenario/seed/duration.")
        else:
            _play_payload(payload)
    elif last_clicked:
        payload = last_replay()
        if payload is not None:
            _play_payload(payload)

    _comparison_table()

    with st.expander("What the live view is showing"):
        st.markdown(
            "- **Left:** the SUMO lane geometry, with vehicles coloured by approach.\n"
            "- **Right:** queue, waiting, throughput-so-far and the simulation clock, "
            "sampled from the same per-second signal environment used in evaluation.\n"
            "- **Final metrics:** computed by the project's shared "
            "`aggregate_traffic_metrics` definition when the episode terminates.\n"
            "- **A replay** is a saved frame sequence, not a fresh SUMO run. "
            "The demo ships replays because cloud containers may not have SUMO."
        )
