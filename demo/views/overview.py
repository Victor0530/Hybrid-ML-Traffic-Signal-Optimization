"""Overview: the project question, headline result and navigation cues."""

from __future__ import annotations

import streamlit as st

from demo.data import load_summary
from demo.state import set_view
from demo.theme import kpi


def render() -> None:
    summary = load_summary()
    fixed_queue = float(summary.loc[summary["controller"] == "fixed", "mean_queue_total_mean"].iloc[0])
    hybrid_queue = float(summary.loc[summary["controller"] == "hybrid", "mean_queue_total_mean"].iloc[0])
    hybrid_waiting = float(
        summary.loc[summary["controller"] == "hybrid", "mean_waiting_total_mean"].iloc[0]
    )
    fixed_waiting = float(
        summary.loc[summary["controller"] == "fixed", "mean_waiting_total_mean"].iloc[0]
    )
    hybrid_travel = float(
        summary.loc[summary["controller"] == "hybrid", "mean_travel_time_s_mean"].iloc[0]
    )
    fixed_travel = float(
        summary.loc[summary["controller"] == "fixed", "mean_travel_time_s_mean"].iloc[0]
    )

    queue_delta = (hybrid_queue / fixed_queue - 1.0) * 100.0
    waiting_delta = (hybrid_waiting / fixed_waiting - 1.0) * 100.0
    travel_delta = (hybrid_travel / fixed_travel - 1.0) * 100.0

    st.markdown(
        f'<div class="kpi-grid">'
        f'{kpi(f"{queue_delta:+.1f}%", "S0 + predictions queue vs fixed time", "lower is better")}'
        f'{kpi(f"{waiting_delta:+.1f}%", "S0 + predictions waiting vs fixed time", "lower is better")}'
        f'{kpi(f"{travel_delta:+.1f}%", "S0 + predictions travel time vs fixed", "lower is better")}'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="note">'
        "<strong>The hybrid (S0 + predictions) is numerically ahead of RL-only, but not "
        "robustly.</strong> It leads on queue, waiting and travel while trailing "
        "slightly on throughput; no hybrid-vs-RL-only comparison survives the "
        "six-pair Bonferroni correction, so the two are not robustly separated. All "
        "three adaptive controllers beat fixed time significantly."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### What you can inspect")
    # Three equal-height cards; the flex CSS in the theme pushes every CTA to
    # the bottom of its card so no card ends shorter than its siblings.
    with st.container(key="overview_cards"):
        left, middle, right = st.columns(3)
        with left:
            st.markdown(
                '<div class="panel"><span class="badge badge-live">Live</span>'
                "<h4>Watch a controller</h4>"
                '<div class="small">Run fixed, actuated, RL-only or hybrid on a fresh '
                "demo seed. The intersection is drawn from SUMO lane geometry and "
                "updates as vehicles move.</div></div>",
                unsafe_allow_html=True,
            )
            if st.button("Watch a live run →", type="primary", width="stretch", key="overview_cta_live"):
                set_view("live")
                st.rerun()
        with middle:
            st.markdown(
                '<div class="panel"><span class="badge badge-replay">Forecast</span>'
                "<h4>Inspect the SL input</h4>"
                '<div class="small">Compare one frozen 300 s-ahead XGBoost/F4 '
                "prediction with the measured count and inspect the feature row the "
                "hybrid controller receives.</div></div>",
                unsafe_allow_html=True,
            )
            if st.button("Inspect a forecast →", width="stretch", key="overview_cta_forecast"):
                set_view("forecast")
                st.rerun()
        with right:
            st.markdown(
                '<div class="panel"><span class="badge badge-replay">Results</span>'
                "<h4>Read the evidence</h4>"
                '<div class="small">The official held-out table, paired bootstrap '
                "intervals and the negative result are shown exactly as recorded in "
                "the final evaluation.</div></div>",
                unsafe_allow_html=True,
            )
            if st.button("Open final results →", width="stretch", key="overview_cta_results"):
                set_view("results")
                st.rerun()

    st.markdown("### System shape")
    st.markdown(
        '<div class="arch">'
        '<span class="arch-node">SUMO intersection</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">5 s observations</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">XGBoost / F4</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">DQN S0 / S0 + predictions</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">green phase</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="note">The 3D signal is the navigation: click the green, amber '
        "or red lens to move between Live run, Forecast and Results. Click the "
        "pole to return here. Keyboard shortcuts 1 / 2 / 3 / 0 do the same. If the "
        "3D signal cannot load, small text links appear in its place.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="small" style="margin-top:1.2rem;">'
        "Official numbers come from the held-out evaluation "
        "(seeds 7000–7003). Live demo runs use fresh seeds 9001–9004 and are "
        "illustrative only; they are never pooled with the official table.</div>",
        unsafe_allow_html=True,
    )