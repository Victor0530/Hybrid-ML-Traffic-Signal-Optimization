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
    REPO_URL,
    VIEWS,
    VIEW_LABELS,
    results_ready,
)
from demo.state import ensure_state, get_view, set_view
from demo.theme import badge, inject_theme
from demo.views import forecast, live, overview, results

PAGE_TITLE = "Adaptive Signal Lab"
PAGE_ICON = "🚦"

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
        "Four controllers, one intersection, fresh demo seeds. The 2.5D view is "
        "drawn from SUMO lane geometry and updates while the episode runs.",
    ),
    "forecast": (
        "Forecast",
        "What the SL model sees",
        "XGBoost/F4 predicts each approach count 300 seconds ahead. The hybrid "
        "controller receives those four numbers; RL-only does not.",
    ),
    "results": (
        "Official evaluation",
        "The held-out result",
        "All three adaptive controllers beat fixed time. The hybrid did not beat "
        "RL-only overall, so the research question is answered negatively.",
    ),
}


def _fallback_signal() -> None:
    st.markdown(
        '<div class="signal-frame" style="padding:1.4rem;text-align:center;">'
        '<div style="font-size:0.68rem;letter-spacing:0.18em;color:#8B98A5;'
        'text-transform:uppercase;margin-bottom:0.8rem;">signal navigation</div>'
        '<div style="display:flex;justify-content:center;gap:0.9rem;">'
        '<span style="width:38px;height:38px;border-radius:50%;background:#2BD576;'
        'box-shadow:0 0 24px rgba(43,213,118,0.55);"></span>'
        '<span style="width:38px;height:38px;border-radius:50%;background:#4a3a1b;'
        'border:1px solid #2a3441;"></span>'
        '<span style="width:38px;height:38px;border-radius:50%;background:#4a2022;'
        'border:1px solid #2a3441;"></span>'
        "</div>"
        '<div class="small" style="margin-top:0.9rem;">3D component not built; '
        "use the view control.</div></div>",
        unsafe_allow_html=True,
    )


def _signal(view: str) -> None:
    height = 400 if view == "overview" else 245
    # The per-view key consumes each component value once. A stable key would
    # keep returning the last clicked view and override the native control.
    selected = signal_nav(
        active=view,
        compact=view != "overview",
        height=height,
        key=f"signal_nav_{view}",
    )
    if selected in VIEWS and selected != view:
        set_view(str(selected))
        st.rerun()
    if not SIGNAL_NAV_AVAILABLE:
        _fallback_signal()


def _header(view: str) -> None:
    eyebrow, title, lede = HEADERS[view]
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"<h1>{title}</h1>", unsafe_allow_html=True)
    st.markdown(f'<div class="lede">{lede}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div style="margin-top:0.7rem;">{badge("SUMO", "live")} '
        f'{badge("frozen model", "replay")} '
        '<span class="small">live demo + recorded evidence</span></div>',
        unsafe_allow_html=True,
    )


def _navigation(view: str) -> None:
    choice = st.segmented_control(
        "Navigate",
        options=list(VIEWS),
        default=view,
        format_func=lambda key: VIEW_LABELS[key],
        label_visibility="collapsed",
        key=f"nav_{view}",
    )
    if choice is not None and choice != view:
        set_view(choice)
        st.rerun()


def _footer() -> None:
    st.markdown(
        '<div class="footer">'
        "Demo episodes are illustrative and use seeds 9001–9004. Official numbers "
        "come from the reserved held-out evaluation (seeds 6000–6003). "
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

    signal_col, header_col = st.columns([0.38, 0.62], gap="large")
    with signal_col:
        _signal(view)
    with header_col:
        _header(view)
        _navigation(view)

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

    _footer()


if __name__ == "__main__":
    main()
