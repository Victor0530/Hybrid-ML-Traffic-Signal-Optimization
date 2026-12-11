"""Official held-out results, the paired comparison and the RL selection trail.

Results answers "what did the controllers do on the reserved held-out seeds?".
Predictor quality on the frozen SL test split is a different question and lives
in the Forecast view; the two evaluations are never pooled.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demo.components.method_link import method_link
from demo.config import (
    CONTROLLER_ORDER,
    CONTROLLERS,
    METRIC_DIRECTION,
    METRIC_LABELS,
    METRIC_UNITS,
    PAIRED_PATH,
    SUMMARY_PATH,
    controller_color,
)
from demo.data import (
    best_controllers,
    comparison_count,
    fmt_p,
    load_paired,
    load_rl_selection,
    load_summary,
    pair_lookup,
    paired_row,
    rl_selection_paired_row,
    rl_selection_scenario_value,
)
from demo.theme import BEST_MARK, badge, html_table


METRIC_CHOICES = {
    "Travel time": "mean_travel_time_s",
    "Queue": "mean_queue_total",
    "Waiting": "mean_waiting_total",
    "Throughput": "throughput_veh_per_h",
}

RL_LABELS = {
    "dqn_s0": "S0 DQN RL-only",
    "s0p_dqn": "S0P DQN hybrid (S0 + predictions)",
    "hybrid_s2": "S1P DQN hybrid (previous)",
    "dqn_s1": "DQN S1",
    "double_dqn_s0": "Double DQN S0",
    "double_dqn": "Double DQN S1",
    "q_learning_s0": "Tabular Q-Learning S0",
    "q_learning": "Tabular Q-Learning S1",
    "sarsa": "SARSA S1",
    "reinforce": "REINFORCE S1",
    "longest_queue_first": "Longest-queue-first",
    "fixed": "Fixed time",
}
RL_ORDER = (
    "dqn_s0",
    "s0p_dqn",
    "hybrid_s2",
    "dqn_s1",
    "double_dqn_s0",
    "double_dqn",
    "q_learning_s0",
    "q_learning",
    "sarsa",
    "reinforce",
    "longest_queue_first",
    "fixed",
)
RL_ROLE = {
    "dqn_s0": "Selected → RL-only",
    "s0p_dqn": "Selected → hybrid",
    "hybrid_s2": "Previous hybrid (archived)",
    "dqn_s1": "Validation-only",
    "double_dqn_s0": "Validation-only",
    "double_dqn": "Validation-only",
    "q_learning_s0": "Validation-only",
    "q_learning": "Validation-only",
    "sarsa": "Validation-only",
    "reinforce": "Validation-only",
    "longest_queue_first": "Validation-only",
    "fixed": "Reference",
}


def _summary_table(summary: pd.DataFrame) -> str:
    """Official mean ± std table with the best value per metric marked."""
    metrics = list(METRIC_CHOICES.values())
    best = {metric: set(best_controllers(metric)) for metric in metrics}
    headers = ["Controller"] + [
        f"{METRIC_LABELS[metric]} ({METRIC_UNITS[metric]})" for metric in metrics
    ]
    rows = []
    marks: dict[tuple[int, int], str] = {}
    classes: dict[tuple[int, int], str] = {}
    subtitles: dict[tuple[int, int], str] = {}
    for r, controller in enumerate(CONTROLLER_ORDER):
        row = summary.loc[summary["controller"].astype(str) == controller].iloc[0]
        cells = [CONTROLLERS[controller].label]
        if CONTROLLERS[controller].subtitle:
            subtitles[(r, 0)] = CONTROLLERS[controller].subtitle
        for c, metric in enumerate(metrics, start=1):
            mean = float(row[f"{metric}_mean"])
            std = float(row[f"{metric}_std"])
            digits = 2 if metric == "mean_queue_total" else (0 if metric == "throughput_veh_per_h" else 1)
            cells.append(f"{mean:.{digits}f} ± {std:.{digits}f}")
            if controller in best[metric]:
                marks[(r, c)] = BEST_MARK
                classes[(r, c)] = "best"
        rows.append(cells)
    return html_table(
        headers,
        rows,
        numeric_from=1,
        marks=marks,
        classes=classes,
        subtitles=subtitles,
    )


def _bar_figure(summary: pd.DataFrame, metric: str) -> go.Figure:
    labels = []
    values = []
    errors = []
    colors = []
    for controller in CONTROLLER_ORDER:
        row = summary.loc[summary["controller"].astype(str) == controller].iloc[0]
        labels.append(CONTROLLERS[controller].short_label)
        values.append(float(row[f"{metric}_mean"]))
        errors.append(float(row[f"{metric}_std"]))
        colors.append(controller_color(controller))

    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker={"color": colors, "line": {"color": "rgba(230,237,243,0.18)", "width": 1}},
            error_y={
                "type": "data",
                "array": errors,
                "visible": True,
                "color": "rgba(230,237,243,0.42)",
                "thickness": 1,
                "width": 4,
            },
            text=[f"{value:.1f}" for value in values],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.3f}<extra></extra>",
        )
    )
    fixed_value = float(
        summary.loc[summary["controller"] == "fixed", f"{metric}_mean"].iloc[0]
    )
    figure.add_hline(
        y=fixed_value,
        line={"color": "rgba(230,237,243,0.35)", "width": 1, "dash": "dot"},
        annotation_text=f"fixed {fixed_value:.1f}",
        annotation_position="top right",
    )
    figure.update_layout(
        height=370,
        margin={"l": 10, "r": 10, "t": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,14,20,0)",
        showlegend=False,
        yaxis_title=f"{METRIC_LABELS[metric]} ({METRIC_UNITS[metric]})".strip(),
        xaxis_title=None,
        font={"color": "#E6EDF3", "size": 14},
        bargap=0.34,
        uirevision="results-bar",
    )
    figure.update_yaxes(gridcolor="rgba(139,152,165,0.10)", zeroline=False)
    figure.update_xaxes(showgrid=False)
    return figure


def _all_pairs_table(paired: pd.DataFrame, metric: str) -> str:
    rows = paired.loc[
        (paired["scope"] == "all") & (paired["metric"] == metric)
    ].copy()
    table_rows = []
    for _, row in rows.iterrows():
        table_rows.append(
            [
                f'{CONTROLLERS[row["controller"]].short_label} vs {CONTROLLERS[row["reference"]].short_label}',
                f'{float(row["mean_diff"]):+.3f}',
                f'[{float(row["ci_low"]):+.3f}, {float(row["ci_high"]):+.3f}]',
                fmt_p(float(row["wilcoxon_p"])),
                f'{int(row["a_better_cells"])}/{int(row["n_cells"])}',
            ]
        )
    return html_table(
        ["Comparison", "Effect", "95% CI", "p (Wilcoxon)", "Better cells"],
        table_rows,
        numeric_from=1,
    )


def _paired_selector(paired: pd.DataFrame) -> None:
    st.markdown("### Paired comparison")
    st.caption(
        "Pick two controllers and a metric. Effects are A − B across the 20 "
        "matched held-out cells; negative travel/queue/waiting favours A, "
        "positive throughput favours A."
    )
    p1, p2, p3 = st.columns(3)
    controller_a = p1.selectbox(
        "Controller A",
        options=CONTROLLER_ORDER,
        index=CONTROLLER_ORDER.index("hybrid"),
        format_func=lambda key: CONTROLLERS[key].one_line_label,
        key="pair_a",
    )
    controller_b = p2.selectbox(
        "Controller B (reference)",
        options=CONTROLLER_ORDER,
        index=CONTROLLER_ORDER.index("rl_only"),
        format_func=lambda key: CONTROLLERS[key].one_line_label,
        key="pair_b",
    )
    metric_label = p3.selectbox(
        "Metric",
        options=list(METRIC_CHOICES),
        index=0,
        key="pair_metric",
    )
    metric = METRIC_CHOICES[metric_label]

    if controller_a == controller_b:
        st.info("Pick two different controllers to see a paired comparison.")
    else:
        pair = pair_lookup(controller_a, controller_b, metric)
        if pair is None:
            st.warning("No paired comparison is recorded for that pair.")
        else:
            unit = METRIC_UNITS[metric]
            with st.container(key="paired_card"):
                cols = st.columns(4)
                cols[0].metric(
                    "Effect (A − B)",
                    f'{pair["mean_diff"]:+.3f} {unit}'.strip(),
                )
                cols[1].metric(
                    "95% CI", f'[{pair["ci_low"]:+.3f}, {pair["ci_high"]:+.3f}]'
                )
                cols[2].metric("p (Wilcoxon)", fmt_p(pair["wilcoxon_p"]))
                cols[3].metric(
                    "Better cells (A)", f'{pair["better_cells"]}/{pair["n_cells"]}'
                )
            direction = METRIC_DIRECTION[metric]
            diff = pair["mean_diff"]
            a_better = (diff < 0 and direction == "lower") or (
                diff > 0 and direction == "higher"
            )
            leader = controller_a if a_better else controller_b
            if diff == 0:
                verdict = "The two controllers are exactly level on this metric."
            else:
                verdict = (
                    f'{CONTROLLERS[leader].label} leads on {METRIC_LABELS[metric].lower()} '
                    f'({abs(diff):.3f} {unit} on average; '
                    f'{CONTROLLERS[controller_a].short_label} is better in '
                    f'{pair["better_cells"]}/{pair["n_cells"]} cells).'
                )
            st.caption(
                f"{verdict} Confidence intervals use 10,000 paired bootstrap "
                "resamples; Wilcoxon p-values are two-sided."
            )

    with st.expander("All six controller pairs (same metric)"):
        st.markdown(
            _all_pairs_table(paired, metric),
            unsafe_allow_html=True,
        )
        threshold = 0.05 / comparison_count()
        st.caption(
            f"Stored directions from `final_paired.csv`. With six pairs, the "
            f"Bonferroni threshold is 0.05 / 6 = {threshold:.4f}; only p-values "
            "below it survive the multiple-comparison correction."
        )


RL_SHORTLIST = ("dqn_s0", "s0p_dqn", "double_dqn_s0", "dqn_s1", "hybrid_s2")
RL_SHORTLIST_ROLE = {
    "dqn_s0": "Selected · RL-only",
    "s0p_dqn": "Selected · hybrid",
    "double_dqn_s0": "Validation-only",
    "dqn_s1": "Validation-only",
    "hybrid_s2": "Previous hybrid",
}


def _rl_shortlist_table(selection: pd.DataFrame) -> str:
    """Five decision-relevant rows; the full grid stays behind one expander."""
    metrics = [
        ("mean_queue_total", "Queue", 3, "lower"),
        ("mean_waiting_total", "Waiting (s)", 1, "lower"),
        ("mean_travel_time_s", "Travel (s)", 1, "lower"),
        ("throughput_veh_per_h", "Throughput (veh/h)", 0, "higher"),
    ]
    best: dict[str, float] = {}
    for key, _, _, direction in metrics:
        values = [float(selection.loc[c, key]) for c in RL_ORDER if c in selection.index]
        best[key] = min(values) if direction == "lower" else max(values)

    rows = []
    marks: dict[tuple[int, int], str] = {}
    classes: dict[tuple[int, int], str] = {}
    for controller in RL_SHORTLIST:
        if controller not in selection.index:
            continue
        r = len(rows)
        record = selection.loc[controller]
        cells = [RL_LABELS[controller]]
        for c, (key, _, digits, _direction) in enumerate(metrics, start=1):
            value = float(record[key])
            cells.append(f"{value:,.{digits}f}")
            if value == best[key]:
                marks[(r, c)] = BEST_MARK
                classes[(r, c)] = "best"
        cells.append(RL_SHORTLIST_ROLE[controller])
        rows.append(cells)
        if controller in {"dqn_s0", "s0p_dqn"}:
            classes[(r, len(metrics) + 1)] = "status-selected"
        elif controller == "hybrid_s2":
            classes[(r, len(metrics) + 1)] = "status-muted"

    return html_table(
        ["Controller"] + [label for _, label, _, _ in metrics] + ["Status"],
        rows,
        numeric_from=1,
        text_columns=(len(metrics) + 1,),
        marks=marks,
        classes=classes,
    )


def _rl_full_table(selection: pd.DataFrame) -> str:
    """The full validation grid, including reward and role text."""
    metrics = [
        ("mean_queue_total", "Queue", 3, "lower"),
        ("mean_waiting_total", "Waiting (s)", 1, "lower"),
        ("mean_travel_time_s", "Travel (s)", 1, "lower"),
        ("throughput_veh_per_h", "Throughput (veh/h)", 0, "higher"),
        ("total_reward", "Reward", 1, "higher"),
    ]
    best: dict[str, float] = {}
    for key, _, _, direction in metrics:
        values = [float(selection.loc[c, key]) for c in RL_ORDER if c in selection.index]
        best[key] = min(values) if direction == "lower" else max(values)

    rows = []
    marks: dict[tuple[int, int], str] = {}
    classes: dict[tuple[int, int], str] = {}
    for controller in RL_ORDER:
        if controller not in selection.index:
            continue
        r = len(rows)
        record = selection.loc[controller]
        cells = [RL_LABELS[controller]]
        for c, (key, _, digits, _direction) in enumerate(metrics, start=1):
            value = float(record[key])
            cells.append(f"{value:,.{digits}f}")
            if value == best[key]:
                marks[(r, c)] = BEST_MARK
                classes[(r, c)] = "best"
        cells.append(RL_ROLE[controller])
        rows.append(cells)
        if controller in {"dqn_s0", "s0p_dqn"}:
            classes[(r, len(metrics) + 1)] = "status-selected"
        elif controller == "hybrid_s2":
            classes[(r, len(metrics) + 1)] = "status-muted"

    return html_table(
        ["Controller"] + [label for _, label, _, _ in metrics] + ["Role"],
        rows,
        numeric_from=1,
        text_columns=(len(metrics) + 1,),
        marks=marks,
        classes=classes,
        scroll=True,
    )


def _rl_selection_section() -> None:
    st.markdown("### RL model selection")
    st.markdown(
        "Before the held-out run, the RL family was chosen on a fixed "
        "**validation** grid: 5 scenarios × seeds 42–45 (20 cells). Each "
        "learned configuration is averaged over three training seeds; "
        "fixed-time and longest-queue-first have one 20-cell evaluation. "
        "These are development numbers, **not** the official held-out results; "
        "see the **Held-out results** tab. "
        "S0 DQN RL-only was selected, and the S0P DQN hybrid "
        "is the final hybrid. The legacy S1P "
        "(formerly S2) hybrid is kept as previous-hybrid evidence; the "
        "Double DQN rows are validation-only comparisons and were not "
        "substituted for either selected controller."
    )
    selection = load_rl_selection().set_index("controller")

    st.markdown(_rl_shortlist_table(selection), unsafe_allow_html=True)
    st.caption(
        "Shortlist: the two selected controllers plus the closest challengers. "
        "★ marks the best validation mean per metric. Reward is omitted here "
        "because reward scales are not comparable across controller families; "
        "the full table keeps it for audit."
    )
    st.caption(
        "S0 = current state · S0P = S0 + four forecasts · S1P = legacy S1 + "
        "forecasts."
    )
    method_link("method_link_results", "What are S0 and S0P? →")

    with st.expander("All 12 validation runs"):
        st.markdown(_rl_full_table(selection), unsafe_allow_html=True)
        st.caption(
            "★ marks the best validation mean per metric (lower is better for "
            "queue, waiting and travel; higher is better for throughput and "
            "reward). Frozen from `results/rl/analysis/rl_validation/` and the "
            "stored per-agent evaluation files via `python -m demo.build_assets`; "
            "nothing is retrained here."
        )

    with st.expander("Why DQN S0 and S0P were selected"):
        hybrid_copy = (
            "**Why the final hybrid uses S0P** (measured validation "
            "means over the same 20 cells): the S0P input records queue "
            f'{float(selection.loc["s0p_dqn", "mean_queue_total"]):.3f}, waiting '
            f'{float(selection.loc["s0p_dqn", "mean_waiting_total"]):.1f} s and travel '
            f'{float(selection.loc["s0p_dqn", "mean_travel_time_s"]):.1f} s. '
            "The legacy S1P hybrid records "
            f'{float(selection.loc["hybrid_s2", "mean_queue_total"]):.3f}, '
            f'{float(selection.loc["hybrid_s2", "mean_waiting_total"]):.1f} s and '
            f'{float(selection.loc["hybrid_s2", "mean_travel_time_s"]):.1f} s; '
            "RL-only S0 records "
            f'{float(selection.loc["dqn_s0", "mean_queue_total"]):.3f}, '
            f'{float(selection.loc["dqn_s0", "mean_waiting_total"]):.1f} s and '
            f'{float(selection.loc["dqn_s0", "mean_travel_time_s"]):.1f} s. '
            "These validation differences are not the official held-out result."
        )
        st.markdown(hybrid_copy)

        st.markdown("**Why DQN S0 was selected** (measured validation pairs, S0 − other):")
        bullets = []
        s0_s1 = rl_selection_paired_row("dqn_s0", "dqn_s1", "mean_queue_total")
        s0_s1_travel = rl_selection_paired_row("dqn_s0", "dqn_s1", "mean_travel_time_s")
        if s0_s1 is not None and s0_s1_travel is not None:
            s0_uneven = rl_selection_scenario_value("dqn_s0", "uneven", "mean_queue_total")
            s1_uneven = rl_selection_scenario_value("dqn_s1", "uneven", "mean_queue_total")
            bullets.append(
                f'- **Versus S1:** queue {float(s0_s1["mean_diff"]):+.3f} '
                f'(95% CI [{float(s0_s1["ci_low"]):+.3f}, {float(s0_s1["ci_high"]):+.3f}], '
                f'p = {fmt_p(float(s0_s1["wilcoxon_p"]))}) and travel '
                f'{float(s0_s1_travel["mean_diff"]):+.3f} s. The gap concentrates on '
                f"`uneven`: queue {s0_uneven:.3f} (S0) vs {s1_uneven:.3f} (S1)."
            )
        s0_ddqn = rl_selection_paired_row("dqn_s0", "double_dqn", "mean_queue_total")
        if s0_ddqn is not None:
            ddqn_s0_queue = float(selection.loc["double_dqn_s0", "mean_queue_total"])
            ddqn_s0_waiting = float(selection.loc["double_dqn_s0", "mean_waiting_total"])
            s0_queue = float(selection.loc["dqn_s0", "mean_queue_total"])
            s0_waiting = float(selection.loc["dqn_s0", "mean_waiting_total"])
            ddqn_s1_queue = float(selection.loc["double_dqn", "mean_queue_total"])
            s1_queue = float(selection.loc["dqn_s1", "mean_queue_total"])
            bullets.append(
                f"- **Versus Double DQN:** Double DQN S0 is numerically slightly "
                f"lower on queue ({ddqn_s0_queue:.3f} vs {s0_queue:.3f}) and waiting "
                f"({ddqn_s0_waiting:.1f} s vs {s0_waiting:.1f} s) than DQN S0, but "
                "the gain is small and does not justify replacing the selected "
                "simpler RL-only controller. Double "
                f"DQN S1 is level with DQN S1 (queue {ddqn_s1_queue:.3f} vs "
                f"{s1_queue:.3f}); the S0−S1 queue difference is "
                f"{float(s0_ddqn['mean_diff']):+.3f} "
                f"(p = {fmt_p(float(s0_ddqn['wilcoxon_p']))})."
            )
        s0_ql = rl_selection_paired_row("dqn_s0", "q_learning", "mean_queue_total")
        s0_ql_waiting = rl_selection_paired_row("dqn_s0", "q_learning", "mean_waiting_total")
        ql_fixed = rl_selection_paired_row("q_learning", "fixed", "mean_queue_total")
        ql_fixed_waiting = rl_selection_paired_row("q_learning", "fixed", "mean_waiting_total")
        if (
            s0_ql is not None
            and s0_ql_waiting is not None
            and ql_fixed is not None
            and ql_fixed_waiting is not None
        ):
            ql_s0_queue = float(selection.loc["q_learning_s0", "mean_queue_total"])
            ql_s0_waiting = float(selection.loc["q_learning_s0", "mean_waiting_total"])
            bullets.append(
                f"- **Versus tabular Q-Learning:** S0 beats both tabular variants "
                f"on queue and waiting. Q-Learning S1 had a lower mean queue than "
                f"fixed ({float(ql_fixed['mean_diff']):+.3f}, "
                f"p = {fmt_p(float(ql_fixed['wilcoxon_p']))}, not significant) but "
                f"its waiting was worse than fixed ({float(ql_fixed_waiting['mean_diff']):+.1f} s, "
                f"p = {fmt_p(float(ql_fixed_waiting['wilcoxon_p']))}). Q-Learning S0 "
                f"had lower waiting ({ql_s0_waiting:.1f} s vs "
                f"{float(selection.loc['q_learning', 'mean_waiting_total']):.1f} s) "
                f"but slightly higher queue ({ql_s0_queue:.3f} vs "
                f"{float(selection.loc['q_learning', 'mean_queue_total']):.3f}); "
                "neither approached DQN S0."
            )
        sarsa_queue = float(selection.loc["sarsa", "mean_queue_total"])
        sarsa_waiting = float(selection.loc["sarsa", "mean_waiting_total"])
        reinforce_queue = float(selection.loc["reinforce", "mean_queue_total"])
        reinforce_waiting = float(selection.loc["reinforce", "mean_waiting_total"])
        lqh_queue = float(selection.loc["longest_queue_first", "mean_queue_total"])
        lqh_waiting = float(selection.loc["longest_queue_first", "mean_waiting_total"])
        bullets.append(
            "- **Additional comparisons:** SARSA "
            f"(queue {sarsa_queue:.3f}, waiting {sarsa_waiting:.1f} s), REINFORCE "
            f"({reinforce_queue:.3f}, {reinforce_waiting:.1f} s) and "
            f"longest-queue-first ({lqh_queue:.3f}, {lqh_waiting:.1f} s) were "
            "evaluated on the same validation grid. All trail DQN S0 on queue, "
            "waiting and travel; longest-queue-first is a non-learning heuristic."
        )
        s0_fixed_queue = rl_selection_paired_row("dqn_s0", "fixed", "mean_queue_total")
        s0_fixed_waiting = rl_selection_paired_row("dqn_s0", "fixed", "mean_waiting_total")
        if s0_fixed_queue is not None and s0_fixed_waiting is not None:
            bullets.append(
                "- **Overall:** DQN S0 remains the selected RL-only controller, "
                "and the S0P DQN hybrid is selected. DQN S0 beats fixed time on queue "
                "in "
                f'{int(s0_fixed_queue["a_better_cells"])}/'
                f'{int(s0_fixed_queue["n_cells"])} cells and on waiting in '
                f'{int(s0_fixed_waiting["a_better_cells"])}/'
                f'{int(s0_fixed_waiting["n_cells"])} cells. Double DQN S0 is a '
                "small numerical improvement but was not substituted for the "
                "selected RL-only controller; the Double DQN rows are "
                "validation-only and do not change the official held-out result."
            )
        st.markdown("\n".join(bullets))


def render() -> None:
    if not SUMMARY_PATH.is_file() or not PAIRED_PATH.is_file():
        st.error(
            "The official result snapshots are missing from `demo/assets/results/`. "
            "Run `python -m demo.build_assets`."
        )
        return

    summary = load_summary()
    paired = load_paired()
    held_tab, pairs_tab, validation_tab, downloads_tab = st.tabs(
        [
            "Held-out results",
            "Paired comparisons",
            "Validation & selection",
            "Downloads",
        ]
    )

    with held_tab:
        st.markdown(
            f"{badge('official held-out', 'replay')} "
            '<span class="small">5 scenarios × 4 reserved seeds = 20 cells per controller. '
            "Seeds 7000–7003 were evaluated once; they are not demo seeds. The earlier "
            "6000–6003 S1P/S2 snapshot is archived pre-redesign evidence only.</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="note"><strong>Results vs Forecast:</strong> this page shows '
            "controller outcomes on the reserved held-out seeds (7000–7003). The "
            "Forecast page shows the quality of the SL predictor on its frozen test "
            "split (seeds 42–45) — a different evaluation of a different artifact. "
            "The two are never pooled.</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Mean ± standard deviation")
        st.markdown(_summary_table(summary), unsafe_allow_html=True)
        st.caption(
            "★ marks the best value per metric: lower is better for travel time, "
            "queue and waiting; higher is better for throughput. "
            "The S0P DQN hybrid is numerically best on queue, waiting and travel; the S0 DQN RL-only "
            "controller is best on throughput. Travel time is measured for completed "
            "vehicles; queue and waiting are summed over the four approaches at each "
            "decision step."
        )

        st.markdown("### Compare one metric")
        choice = st.segmented_control(
            "Metric",
            options=list(METRIC_CHOICES),
            default="Travel time",
            key="results_metric",
        )
        metric = METRIC_CHOICES.get(choice or "Travel time", "mean_travel_time_s")
        st.plotly_chart(
            _bar_figure(summary, metric),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            "Bars show the mean; error bars show ±1 standard deviation across the 20 "
            "held-out cells. The dotted line is the fixed-time mean."
        )

        adaptive = ("actuated", "rl_only", "hybrid")
        metric_ps = []
        for controller in adaptive:
            for metric_name in (
                "mean_queue_total",
                "mean_waiting_total",
                "mean_travel_time_s",
            ):
                row = paired_row(controller, "fixed", metric_name)
                if row is not None:
                    metric_ps.append(float(row["wilcoxon_p"]))
        if metric_ps:
            worst = max(metric_ps)
            st.markdown(
                '<div class="note">'
                "All three adaptive controllers beat fixed time on queue, waiting and "
                f"travel time across the 20 held-out cells (largest paired Wilcoxon "
                f"p = {fmt_p(worst)}). The interesting question is therefore not "
                "adaptive versus fixed; it is whether the hybrid improves on RL-only."
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("### Hybrid vs RL-only")
        travel = paired_row("hybrid", "rl_only", "mean_travel_time_s")
        queue = paired_row("hybrid", "rl_only", "mean_queue_total")
        waiting = paired_row("hybrid", "rl_only", "mean_waiting_total")
        throughput = paired_row("hybrid", "rl_only", "throughput_veh_per_h")
        reward = paired_row("hybrid", "rl_only", "total_reward")
        threshold = 0.05 / comparison_count()
        if (
            travel is not None
            and queue is not None
            and waiting is not None
            and throughput is not None
            and reward is not None
        ):
            st.markdown(
                '<div class="note">'
                "<strong>The hybrid is numerically ahead, not a robust win.</strong><br>"
                f"Queue: {float(queue['mean_diff']):+.3f} vehicles "
                f"(95% CI {float(queue['ci_low']):+.3f} to {float(queue['ci_high']):+.3f}), "
                f"p = {fmt_p(float(queue['wilcoxon_p']))}, "
                f"{int(queue['a_better_cells'])}/{int(queue['n_cells'])} cells. "
                f"Waiting: {float(waiting['mean_diff']):+.3f} s "
                f"(95% CI {float(waiting['ci_low']):+.3f} to {float(waiting['ci_high']):+.3f}), "
                f"p = {fmt_p(float(waiting['wilcoxon_p']))}, "
                f"{int(waiting['a_better_cells'])}/{int(waiting['n_cells'])} cells. "
                f"Travel: {float(travel['mean_diff']):+.3f} s "
                f"(95% CI {float(travel['ci_low']):+.3f} to {float(travel['ci_high']):+.3f}), "
                f"p = {fmt_p(float(travel['wilcoxon_p']))}, "
                f"{int(travel['a_better_cells'])}/{int(travel['n_cells'])} cells. "
                f"Throughput: {float(throughput['mean_diff']):+.3f} veh/h "
                f"(95% CI {float(throughput['ci_low']):+.3f} to {float(throughput['ci_high']):+.3f}), "
                f"p = {fmt_p(float(throughput['wilcoxon_p']))}. "
                f"Reward: {float(reward['mean_diff']):+.3f} "
                f"(95% CI {float(reward['ci_low']):+.3f} to {float(reward['ci_high']):+.3f}), "
                f"p = {fmt_p(float(reward['wilcoxon_p']))}.<br><br>"
                f"With six controller pairs, the Bonferroni threshold is "
                f"0.05 / 6 = {threshold:.4f}. None of the hybrid-vs-RL-only "
                "comparisons survives that correction, so the gain is nominal: the "
                "hybrid is not robustly separated from RL-only, not a demonstrated win."
                "</div>",
                unsafe_allow_html=True,
            )

    with pairs_tab:
        _paired_selector(paired)

    with validation_tab:
        _rl_selection_section()
        st.markdown("### Why the hybrid changed")
        st.markdown(
            '<div class="note">The earlier S1P (formerly S2) hybrid, evaluated on the '
            "archived 6000–6003 run, recorded queue 17.388, waiting 360.124 s and "
            "travel 120.546 s. The final hybrid uses S0 plus the four forecasts "
            "and records queue 15.218, waiting 320.238 s and travel 114.626 s on the "
            "new 7000–7003 held-out run. The old snapshot is kept under "
            "<code>results/before_state_redesign/</code> as pre-redesign evidence only "
            "and is not part of the official table.</div>",
            unsafe_allow_html=True,
        )

    with downloads_tab:
        st.markdown("### Download the frozen tables")
        st.caption(
            "These are the exact snapshots rendered above. The CSV files are the "
            "audit trail; the page does not recompute them."
        )
        left, right = st.columns(2)
        with left:
            st.download_button(
                "Download final_summary.csv",
                data=SUMMARY_PATH.read_bytes(),
                file_name="final_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        with right:
            st.download_button(
                "Download final_paired.csv",
                data=PAIRED_PATH.read_bytes(),
                file_name="final_paired.csv",
                mime="text/csv",
                width="stretch",
            )