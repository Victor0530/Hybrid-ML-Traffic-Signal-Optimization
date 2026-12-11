"""Reference page for the state and feature-set notation used by the demo."""

from __future__ import annotations

import streamlit as st

from demo.theme import badge, html_table


def _states_table() -> str:
    rows = [
        [
            "S0",
            "20",
            "Four approach counts, four queue lengths, four mean speeds and eight "
            "phase one-hot bits.",
            "Selected RL-only controller; base vector for S0P.",
        ],
        [
            "S1",
            "21",
            "S0 plus time in the current phase.",
            "State ablation; tabular agents.",
        ],
        [
            "S0P",
            "24",
            "S0 plus four 300 s-ahead XGBoost/F4 predictions. No time-in-phase scalar.",
            "Selected hybrid controller.",
        ],
        [
            "S1P",
            "25",
            "S1 plus four predictions. This is the old S2 vector; the name S2 is "
            "kept only as a legacy checkpoint alias.",
            "Validation comparison and archived previous hybrid.",
        ],
    ]
    return html_table(
        ["State", "Size", "What it contains", "Where it is used"],
        rows,
        numeric_from=1,
        text_columns=(0, 2, 3),
    )


def _features_table() -> str:
    rows = [
        [
            "F0",
            "7",
            "Current vehicle_count, no_vehicles, sensor_missing and four direction "
            "one-hot bits.",
            "Minimal current-state baseline.",
        ],
        [
            "F1",
            "19",
            "F0 plus count lags at 5, 15, 30, 60, 180 and 300 s, and rolling means "
            "and standard deviations over 60, 180 and 300 s.",
            "Momentum and recent variability.",
        ],
        [
            "F2",
            "26",
            "F1 plus queue_length, mean_speed, waiting_time, occupancy and 60 s "
            "rolling means for queue, speed and waiting.",
            "Adds congestion state.",
        ],
        [
            "F3",
            "36",
            "F2 plus eight phase one-hots, time_in_phase and phase_duration.",
            "Adds signal context.",
        ],
        [
            "F4",
            "41",
            "F3 plus count_total, count_range, count_share, queue_total and "
            "queue_range.",
            "Adds cross-direction imbalance; the selected predictor's feature set.",
        ],
    ]
    return html_table(
        ["Feature set", "Count", "What it adds", "Why it matters"],
        rows,
        numeric_from=1,
        text_columns=(0, 2, 3),
    )


def render() -> None:
    st.markdown(
        f"{badge('reference', 'replay')} "
        '<span class="small">The shorthand used on the Forecast and Results pages, '
        "collected in one place so the evaluation pages can stay focused on evidence."
        "</span>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="note"><strong>Two different shorthands.</strong> '
        "<code>S</code> names the <em>state vector</em> the RL controller sees. "
        "<code>F</code> names the <em>feature set</em> the supervised predictor is "
        "trained on. They meet only in the hybrid: XGBoost/F4 produces four counts, "
        "and those counts are appended to S0 to make S0P.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Controller states")
    st.markdown(_states_table(), unsafe_allow_html=True)
    st.caption(
        "S0 is deliberately compact: current demand, congestion and the current "
        "phase, without a hand-crafted forecast. S1 adds the raw time-in-phase "
        "scalar. S1P, the earlier hybrid input, was worse than S0 on validation; "
        "S0P removes that scalar but keeps the four forecasts."
    )

    st.markdown("### Predictor feature sets")
    st.markdown(_features_table(), unsafe_allow_html=True)
    st.markdown(
        '<div class="note"><strong>How they connect.</strong> '
        '<div class="arch">'
        '<span class="arch-node">F4 frame</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">XGBoost / F4</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">4 × 300 s counts</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">S0P state</span>'
        '<span class="arch-arrow">→</span>'
        '<span class="arch-node">DQN</span>'
        "</div>"
        "The predictor is frozen while the controller is evaluated. The hybrid "
        "does not refit it; it only appends the four predictions to the S0 vector."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Why F4, if the ablation was not decisive?")
    st.markdown(
        "The largest validation gain came from F0 → F1, the count-history features. "
        "F1 → F2 and F2 → F3 added progressively less, and F3 → F4 was not a clear "
        "MAE win in the untuned ablation (4.9328 for F4 versus 4.9084 for F3). F4 "
        "was retained for three reasons: it was pre-registered as the main feature "
        "set, the tuned F4 XGBoost was the best overall validation model, and the "
        "cross-direction features are interpretable for the hybrid. The report "
        "states this as a weak ablation justification rather than claiming F4 is "
        "decisively better."
    )
    st.caption(
        "Source: `docs/assignment_report.md` (state and feature-set definitions, "
        "F0–F4 ablation) and `docs/hybrid_state_redesign.md` (S1P → S0P redesign)."
    )
