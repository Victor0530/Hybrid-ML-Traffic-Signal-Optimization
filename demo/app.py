"""Streamlit demo entry point.

Run locally with:
    streamlit run demo/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Allow `streamlit run demo/app.py` from the project root without installing
# the project as a package. Streamlit puts the script directory on sys.path,
# not the repository root, so `demo.*` imports need this bootstrap.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.components.signal_nav import SIGNAL_NAV_AVAILABLE, signal_nav
from demo.config import (
    PRIMARY_VIEWS,
    REPO_URL,
    SIGNAL_COMPACT,
    SIGNAL_HEIGHT,
    VIEWS,
    VIEW_LABELS,
    results_ready,
)
from demo.state import ensure_state, get_view, set_view
from demo.theme import badge, inject_theme
from demo.views import data, forecast, live, method, overview, results

PAGE_TITLE = "Adaptive Signal Lab"
PAGE_ICON = "🚦"

SIGNAL_CONSUMED_KEY = "demo_signal_consumed"

HEADERS = {
    "overview": (
        "Adaptive traffic signal lab",
        "Can a hybrid SL + RL controller beat fixed-time signals?",
        "A SUMO intersection, a frozen XGBoost forecast and two DQN controllers. "
        "Watch a run, inspect the prediction, then read the held-out result.",
    ),
    "live": (
        "Live run",
        "Watch a controller choose phases",
        "Pick a controller, scenario, seed and duration, then run one fresh demo "
        "episode. The intersection and its queue, waiting, throughput and clock "
        "cards update about once per second while SUMO runs.",
    ),
    "forecast": (
        "Forecast",
        "How good is the SL predictor?",
        "A frozen test-set diagnostic of the selected XGBoost/F4 model: predicted "
        "versus actual 300 s-ahead counts. This page judges the predictor, not the "
        "controllers — controller outcomes on reserved seeds live in Results.",
    ),
    "results": (
        "Official evaluation",
        "The held-out result",
        "Controller outcomes on the reserved held-out seeds: all three adaptive "
        "controllers beat fixed time, and the S0P DQN hybrid is numerically ahead of "
        "RL-only on queue, waiting and travel without a robust statistical win. "
        "Predictor quality on the frozen SL test split is a separate question, "
        "answered in Forecast.",
    ),
    "method": (
        "Reference",
        "States, features and notation",
        "What S0, S1, S0P and S1P mean, what the F0–F4 feature sets add, and how "
        "the four supervised predictions become the hybrid controller's input.",
    ),
    "data": (
        "Reference",
        "Data and artifacts",
        "The canonical 20-run dataset, its chronological split, the held-out "
        "evaluation scope, and the saved files behind every number in the demo.",
    ),
}


def _fallback_nav(view: str) -> None:
    """Small text links, rendered only when the 3D component is unavailable.

    When the component exists but WebGL fails, the component shows its own
    in-frame fallback buttons instead; this path covers a missing/broken build.
    """
    with st.container(key="fallback_nav"):
        st.markdown(
            '<div class="small" style="text-align:center;margin-bottom:0.4rem;">'
            "3D signal unavailable — navigate with these links:</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(len(PRIMARY_VIEWS))
        for col, key in zip(cols, PRIMARY_VIEWS):
            with col:
                label = VIEW_LABELS[key] + (" •" if key == view else "")
                if st.button(label, key=f"fallback_nav_{key}", width="stretch"):
                    if key != view:
                        set_view(key)
                        st.rerun()


def _secondary_nav(view: str) -> None:
    """Reference strip for the utility pages, separate from the 3D signal.

    The signal has exactly three lenses; Overview, Method and Data are the
    home/reference destinations, not further demo steps, so they live here
    instead of becoming lenses.
    """
    items = (
        ("overview", "Overview"),
        ("method", "Method & notation"),
        ("data", "Data & artifacts"),
    )
    with st.container(key="secondary_nav"):
        cols = st.columns(len(items), gap="small")
        for col, (key, label) in zip(cols, items):
            with col:
                active = key == view
                if st.button(
                    label,
                    key=f"secondary_nav_{key}",
                    type="primary" if active else "secondary",
                    width="stretch",
                ):
                    if not active:
                        set_view(key)
                        st.rerun()


def _signal(view: str) -> None:
    """One persistent signal, identical size on every view.

    A stable component key keeps the same iframe (and WebGL context) alive
    across navigation and live-run updates. The returned value is consumed
    once: a stale click value must never override button-driven navigation.
    """
    with st.container(key="signal_wrap"):
        selected = signal_nav(
            active=view,
            compact=SIGNAL_COMPACT,
            height=SIGNAL_HEIGHT,
            key="signal_nav",
        )
    consumed = st.session_state.get(SIGNAL_CONSUMED_KEY)
    if selected in VIEWS and selected != consumed:
        st.session_state[SIGNAL_CONSUMED_KEY] = selected
        if selected != view:
            set_view(str(selected))
            st.rerun()


def _header(view: str) -> None:
    eyebrow, title, lede = HEADERS[view]
    st.markdown(
        f'<div class="page-head">'
        f'<div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1>"
        f'<div class="lede">{lede}</div>'
        f'<div style="margin-top:0.7rem;">{badge("SUMO", "live")} '
        f'{badge("frozen model", "replay")} '
        '<span class="small">live demo + recorded evidence</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _footer() -> None:
    st.markdown(
        '<div class="footer">'
        "Demo episodes are illustrative and use seeds 9001–9004. Official numbers "
        "come from the reserved held-out evaluation (seeds 7000–7003). "
        f'<a href="{REPO_URL}" target="_blank">GitHub</a> · '
        f'<a href="{REPO_URL}/blob/main/docs/final_report.md" target="_blank">Technical report</a> · '
        f'<a href="{REPO_URL}/blob/main/docs/reproduction.md" target="_blank">Reproduction</a>'
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()
    ensure_state()
    view = get_view()

    _header(view)
    if SIGNAL_NAV_AVAILABLE:
        _signal(view)
    else:
        _fallback_nav(view)
    _secondary_nav(view)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    if view in {"overview", "results"} and not results_ready():
        st.error(
            "The official result snapshot is missing from `demo/assets/results/`. "
            "Run `python -m demo.build_assets`."
        )
        _footer()
        return

    if view == "overview":
        overview.render()
    elif view == "live":
        live.render()
    elif view == "forecast":
        forecast.render()
    elif view == "results":
        results.render()
    elif view == "method":
        method.render()
    elif view == "data":
        data.render()

    _footer()


if __name__ == "__main__":
    main()