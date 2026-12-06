"""Official held-out results and the paired comparison."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demo.config import (
    CONTROLLER_ORDER,
    CONTROLLERS,
    METRIC_LABELS,
    METRIC_UNITS,
    PAIRED_PATH,
    SUMMARY_PATH,
    controller_color,
)
from demo.data import (
    comparison_count,
    fmt_p,
    load_paired,
    load_summary,
    paired_row,
)
from demo.theme import badge


METRIC_CHOICES = {
    "Travel time": "mean_travel_time_s",
    "Queue": "mean_queue_total",
    "Waiting": "mean_waiting_total",
    "Throughput": "throughput_veh_per_h",
}


def _summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for controller in CONTROLLER_ORDER:
        row = summary.loc[summary["controller"].astype(str) == controller].iloc[0]
        label = CONTROLLERS[controller].label
        rows.append(
            {
                "Controller": label,
                "Travel time (s)": f"{row['mean_travel_time_s_mean']:.1f} ± {row['mean_travel_time_s_std']:.1f}",
                "Queue (veh)": f"{row['mean_queue_total_mean']:.2f} ± {row['mean_queue_total_std']:.2f}",
                "Waiting (s)": f"{row['mean_waiting_total_mean']:.1f} ± {row['mean_waiting_total_std']:.1f}",
                "Throughput (veh/h)": f"{row['throughput_veh_per_h_mean']:.0f} ± {row['throughput_veh_per_h_std']:.0f}",
            }
        )
    return pd.DataFrame(rows)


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
        font={"color": "#E6EDF3"},
        bargap=0.34,
    )
    figure.update_yaxes(gridcolor="rgba(139,152,165,0.10)", zeroline=False)
    figure.update_xaxes(showgrid=False)
    return figure


def _paired_table(paired: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = paired.loc[
        (paired["scope"] == "all") & (paired["metric"] == metric)
    ].copy()
    rows["Comparison"] = rows.apply(
        lambda row: f"{CONTROLLERS[row['controller']].short_label} vs {CONTROLLERS[row['reference']].short_label}",
        axis=1,
    )
    rows["Effect"] = rows["mean_diff"].map(lambda value: f"{value:+.3f}")
    rows["95% CI"] = rows.apply(
        lambda row: f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]", axis=1
    )
    rows["p (Wilcoxon)"] = rows["wilcoxon_p"].map(fmt_p)
    rows["Better cells"] = rows.apply(
        lambda row: f"{int(row['a_better_cells'])}/{int(row['n_cells'])}", axis=1
    )
    return rows.loc[:, ["Comparison", "Effect", "95% CI", "p (Wilcoxon)", "Better cells"]]


def render() -> None:
    if not SUMMARY_PATH.is_file() or not PAIRED_PATH.is_file():
        st.error(
            "The official result snapshots are missing from `demo/assets/results/`. "
            "Run `python -m demo.build_assets`."
        )
        return

    summary = load_summary()
    paired = load_paired()
    st.markdown(
        f"{badge('official held-out', 'replay')} "
        '<span class="small">5 scenarios × 4 reserved seeds = 20 cells per controller. '
        "Seeds 6000–6003 were evaluated once; they are not demo seeds.</span>",
        unsafe_allow_html=True,
    )

    st.markdown("### Mean ± standard deviation")
    st.dataframe(_summary_table(summary), hide_index=True, width="stretch")
    st.caption(
        "Travel time is measured for completed vehicles. Queue and waiting are summed "
        "over the four approaches at each decision step."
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

    st.markdown("### Paired comparison")
    st.dataframe(
        _paired_table(paired, metric),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Effects are controller minus reference; negative travel/queue/waiting is "
        "better. Confidence intervals use 10,000 paired bootstrap resamples. "
        "Wilcoxon p-values are two-sided."
    )

    adaptive = ("actuated", "rl_only", "hybrid")
    metric_ps = []
    for controller in adaptive:
        for metric_name in ("mean_queue_total", "mean_waiting_total", "mean_travel_time_s"):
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

    st.markdown("### The negative result")
    travel = paired_row("hybrid", "rl_only", "mean_travel_time_s")
    queue = paired_row("hybrid", "rl_only", "mean_queue_total")
    waiting = paired_row("hybrid", "rl_only", "mean_waiting_total")
    threshold = 0.05 / comparison_count()
    if travel is not None and queue is not None and waiting is not None:
        st.markdown(
            '<div class="negative">'
            "<strong>Hybrid vs RL-only is statistically tied overall.</strong><br>"
            f"Travel time: {float(travel['mean_diff']):+.3f} s "
            f"(95% CI {float(travel['ci_low']):+.3f} to {float(travel['ci_high']):+.3f}), "
            f"p = {fmt_p(float(travel['wilcoxon_p']))}. "
            f"Queue: {float(queue['mean_diff']):+.3f} vehicles, "
            f"p = {fmt_p(float(queue['wilcoxon_p']))}. "
            f"Waiting: {float(waiting['mean_diff']):+.3f} s, "
            f"p = {fmt_p(float(waiting['wilcoxon_p']))}.<br><br>"
            f"With six controller pairs, the Bonferroni threshold is "
            f"0.05 / 6 = {threshold:.4f}. The travel-time result is not robust "
            "to that correction, and the queue and waiting comparisons are not "
            "significant. The extra SL forecasts did not produce a clear control "
            "advantage."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Download the frozen tables")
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
