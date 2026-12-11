"""Forecast view: the selected XGBoost/F4 predictor's frozen test diagnostic.

This page judges the SL predictor on the held-out test split. It is not a
comparison of all SL candidates (their validation-only numbers live in a
collapsible table) and not a controller evaluation (Results owns that).
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demo.components.method_link import method_link
from demo.config import FORECAST_FEATURES_PATH, FORECAST_PREDICTIONS_PATH
from demo.data import (
    load_feature_sample,
    load_forecast_metrics,
    load_forecast_predictions,
    load_sl_selection,
)
from demo.theme import badge, html_table


META_COLUMNS = {
    "run_id",
    "scenario",
    "seed",
    "simulation_time",
    "direction",
    "actual",
    "prediction",
}

SL_MODEL_LABELS = {
    "xgboost": "XGBoost",
    "hist_gradient_boosting": "HistGradientBoosting",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "persistence": "Persistence",
    "knn": "KNN",
    "mlp": "MLP",
    "blend_hgb_xgb": "HGB + XGB blend",
    "blend_hgb_xgb_weighted": "HGB + XGB blend",
}

SL_STATUS_LABELS = {
    "selected": "Selected",
    "validation_only": "Validation-only",
    "blend_not_selected": "Blend — not selected",
}


def _feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {
        "Current approach": [],
        "Signal state": [],
        "History and lags": [],
        "Network aggregates": [],
    }
    for column in columns:
        if column.startswith(("phase_", "time_in_phase", "phase_duration")):
            groups["Signal state"].append(column)
        elif column.startswith(
            (
                "count_lag_",
                "count_roll_",
                "queue_roll_",
                "speed_roll_",
                "waiting_roll_",
            )
        ):
            groups["History and lags"].append(column)
        elif column in {"count_total", "count_range", "count_share", "queue_total", "queue_range"}:
            groups["Network aggregates"].append(column)
        else:
            groups["Current approach"].append(column)
    return {name: values for name, values in groups.items() if values}


def _scatter(predictions: pd.DataFrame, selected: pd.Series | None) -> go.Figure:
    actual = predictions["actual"].to_numpy()
    predicted = predictions["prediction"].to_numpy()
    limit = max(float(actual.max()), float(predicted.max()), 1.0) * 1.03
    figure = go.Figure()
    figure.add_trace(
        go.Scattergl(
            x=actual,
            y=predicted,
            mode="markers",
            marker={"size": 4, "color": "rgba(34,211,238,0.34)"},
            name="held-out test",
            hovertemplate="actual %{x:.0f}<br>predicted %{y:.1f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, limit],
            y=[0, limit],
            mode="lines",
            line={"color": "rgba(230,237,243,0.45)", "dash": "dot", "width": 1},
            name="perfect forecast",
            hoverinfo="skip",
        )
    )
    if selected is not None:
        figure.add_trace(
            go.Scatter(
                x=[float(selected["actual"])],
                y=[float(selected["prediction"])],
                mode="markers",
                marker={"size": 12, "color": "#F5A623", "line": {"color": "#0A0E14", "width": 2}},
                name="selected sample",
                hovertemplate="actual %{x:.0f}<br>predicted %{y:.1f}<extra></extra>",
            )
        )
    figure.update_layout(
        height=380,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,14,20,0)",
        font={"color": "#E6EDF3", "size": 14},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        xaxis_title="Actual vehicle count (300 s ahead)",
        yaxis_title="Predicted count",
        uirevision="forecast-scatter",
    )
    figure.update_xaxes(gridcolor="rgba(139,152,165,0.10)", range=[0, limit])
    figure.update_yaxes(gridcolor="rgba(139,152,165,0.10)", range=[0, limit])
    return figure


def _histogram(predictions: pd.DataFrame) -> go.Figure:
    errors = predictions["error"].to_numpy()
    figure = go.Figure(
        go.Histogram(
            x=errors,
            nbinsx=48,
            marker={"color": "#22D3EE", "line": {"color": "rgba(10,14,20,0.6)", "width": 0.5}},
            hovertemplate="error %{x:.1f}<br>count %{y}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line={"color": "rgba(230,237,243,0.45)", "dash": "dot"})
    figure.update_layout(
        height=280,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,14,20,0)",
        font={"color": "#E6EDF3", "size": 14},
        bargap=0.05,
        xaxis_title="Signed error (predicted − actual)",
        yaxis_title="Rows",
        uirevision="forecast-histogram",
    )
    figure.update_xaxes(gridcolor="rgba(139,152,165,0.10)")
    figure.update_yaxes(gridcolor="rgba(139,152,165,0.10)")
    return figure


def _row_key(row: pd.Series) -> str:
    return f'{row["run_id"]}|{int(row["simulation_time"])}|{row["direction"]}'


def _row_label(row: pd.Series) -> str:
    return (
        f'{row["run_id"]} · t={float(row["simulation_time"]):.0f}s · {row["direction"]} · '
        f'actual {float(row["actual"]):.0f} → predicted {float(row["prediction"]):.1f}'
    )


def _sample_picker(sample: pd.DataFrame) -> pd.Series | None:
    """Filter by scenario / seed / approach, then pick one of the 120 rows."""
    f1, f2, f3 = st.columns(3)
    scenarios = ["All"] + sorted(sample["scenario"].unique().tolist())
    seeds = ["All"] + sorted(int(seed) for seed in sample["seed"].unique())
    approaches = ["All"] + sorted(sample["direction"].unique().tolist())
    scenario_filter = f1.selectbox("Filter: scenario", scenarios, key="forecast_filter_scenario")
    seed_filter = f2.selectbox("Filter: seed", seeds, key="forecast_filter_seed")
    approach_filter = f3.selectbox("Filter: approach", approaches, key="forecast_filter_approach")

    filtered = sample
    if scenario_filter != "All":
        filtered = filtered.loc[filtered["scenario"] == scenario_filter]
    if seed_filter != "All":
        filtered = filtered.loc[filtered["seed"] == int(seed_filter)]
    if approach_filter != "All":
        filtered = filtered.loc[filtered["direction"] == approach_filter]

    if filtered.empty:
        st.selectbox(
            "Sample row",
            options=["No rows match these filters"],
            disabled=True,
            key="forecast_sample",
        )
        st.info("No sample rows match all three filters — widen one of them.")
        return None

    keys = [_row_key(row) for _, row in filtered.iterrows()]
    labels = {_row_key(row): _row_label(row) for _, row in filtered.iterrows()}
    representative = filtered[
        (filtered["actual"] >= 10)
        & ((filtered["prediction"] - filtered["actual"]).abs() <= 4)
    ]
    if len(representative):
        # Prefer a medium-scenario row with the smallest error for the default
        # view; the picker still contains every filtered row.
        representative = representative.assign(
            _medium=(representative["scenario"] != "medium").astype(int),
            _error=(representative["prediction"] - representative["actual"]).abs(),
        ).sort_values(["_medium", "_error"], kind="stable")
    default_key = (
        _row_key(representative.iloc[0]) if len(representative) else keys[0]
    )
    selected_key = st.selectbox(
        "Sample row",
        options=keys,
        index=keys.index(default_key),
        format_func=lambda key: labels.get(key, key),
        key="forecast_sample",
    )
    match = filtered.loc[[_row_key(row) == selected_key for _, row in filtered.iterrows()]]
    return match.iloc[0] if len(match) else filtered.iloc[0]


SL_SHORTLIST = (
    ("xgboost", "tuned"),
    ("blend_hgb_xgb_weighted", "weighted (0.3 HGB / 0.7 XGB)"),
    ("hist_gradient_boosting", "tuned"),
    ("xgboost", "untuned"),
)


def _sl_row_label(record: pd.Series) -> str:
    label = SL_MODEL_LABELS.get(str(record["model"]), str(record["model"]))
    return f'{label} · {record["variant"]}'


def _sl_shortlist_table(selection: pd.DataFrame) -> str:
    rows = []
    classes: dict[tuple[int, int], str] = {}
    for model, variant in SL_SHORTLIST:
        match = selection.loc[
            (selection["model"].astype(str) == model)
            & (selection["variant"].astype(str) == variant)
        ]
        if match.empty:
            continue
        record = match.iloc[0]
        r = len(rows)
        status = str(record["status"])
        rows.append(
            [
                _sl_row_label(record),
                f'{float(record["val_mae"]):.4f}',
                f'{float(record["val_rmse"]):.4f}',
                f'{float(record["val_r2"]):.4f}',
                SL_STATUS_LABELS.get(status, status),
            ]
        )
        if status == "selected":
            classes[(r, 4)] = "status-selected"
        elif status != "validation_only":
            classes[(r, 4)] = "status-muted"
    return html_table(
        ["Model (F4 features)", "Val MAE", "Val RMSE", "Val R²", "Status"],
        rows,
        numeric_from=1,
        text_columns=(4,),
        classes=classes,
    )


def _sl_full_table(selection: pd.DataFrame) -> str:
    selection = selection.sort_values(
        by=["status", "val_mae"],
        key=lambda column: column.map(lambda value: value != "selected")
        if column.name == "status"
        else column,
    )
    rows = []
    classes: dict[tuple[int, int], str] = {}
    for index, (_, record) in enumerate(selection.iterrows()):
        status = str(record["status"])
        rows.append(
            [
                _sl_row_label(record),
                f'{float(record["val_mae"]):.4f}',
                f'{float(record["val_rmse"]):.4f}',
                f'{float(record["val_r2"]):.4f}',
                SL_STATUS_LABELS.get(status, status),
            ]
        )
        if status == "selected":
            classes[(index, 4)] = "status-selected"
        elif status != "validation_only":
            classes[(index, 4)] = "status-muted"
    return html_table(
        ["Model (F4 features)", "Val MAE", "Val RMSE", "Val R²", "Role"],
        rows,
        numeric_from=1,
        text_columns=(4,),
        classes=classes,
        scroll=True,
    )


def _sl_selection_section() -> None:
    selection = load_sl_selection()
    st.markdown("### SL model selection")
    st.markdown(
        "Every SL candidate was compared on the **validation** split. "
        "XGBoost/F4 (tuned) was selected; the other rows are validation-only "
        "evidence, not finalists, including the additional KNN and MLP "
        "comparisons that did not displace it. Only the selected model was "
        "then scored once on the test split shown above."
    )
    st.markdown(_sl_shortlist_table(selection), unsafe_allow_html=True)
    st.caption(
        "Shortlist: the selected model plus the closest alternatives. F4 = the "
        "full 41-feature set."
    )
    method_link("method_link_forecast", "What are F0–F4? →")

    weighted = selection.loc[selection["model"] == "blend_hgb_xgb_weighted"]
    if len(weighted):
        record = weighted.iloc[0]
        st.caption(
            f'The 0.3/0.7 HGB+XGB blend reached a slightly lower validation MAE '
            f'({float(record["val_mae"]):.4f}), but its paired MAE difference versus '
            f'XGBoost was {float(record["paired_mae_diff_vs_selected"]):+.4f} '
            f'(95% CI {float(record["paired_ci_low"]):+.4f} to '
            f'{float(record["paired_ci_high"]):+.4f}), so the simpler single model '
            "was kept."
        )

    with st.expander("All 12 SL candidates"):
        st.markdown(_sl_full_table(selection), unsafe_allow_html=True)
        st.caption(
            "Validation split only (9,600 rows, seeds 42–45). Frozen from "
            "`results/sl/metrics/F4/summary.csv`, the additional KNN/MLP validation "
            "summary and the blend bootstrap via `python -m demo.build_assets`; "
            "nothing is refit here. KNN and MLP were additional validation "
            "comparisons and did not displace the selected XGBoost/F4 model."
        )


def render() -> None:
    if not FORECAST_FEATURES_PATH.is_file() or not FORECAST_PREDICTIONS_PATH.is_file():
        st.error(
            "The forecast snapshots are missing from `demo/assets/forecast/`. "
            "Run `python -m demo.build_assets`."
        )
        return

    sample = load_feature_sample()
    predictions = load_forecast_predictions()
    metrics = load_forecast_metrics()
    feature_columns = [column for column in sample.columns if column not in META_COLUMNS]

    diagnostic_tab, features_tab, models_tab = st.tabs(
        ["Diagnostic", "Feature row", "Model selection"]
    )

    with diagnostic_tab:
        st.markdown(
            f"{badge('frozen test split', 'replay')} "
            '<span class="small">XGBoost / F4, 41 features, 300 s horizon at 5 s '
            "sampling. Predictions were generated once from the frozen model; this "
            "page does no fitting.</span>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="kpi-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));">'
            '<div class="kpi"><div class="kpi-label" style="margin-top:0;">'
            "<strong>What this is</strong></div>"
            '<div class="small">The selected XGBoost/F4 predictor’s diagnostic on the '
            "frozen SL test split: 4,800 rows (seeds 42–45, t = 3005–3300 s), scored "
            "once after model selection. It answers one question: how good is the "
            "demand forecast that feeds the hybrid controller?</div></div>"
            '<div class="kpi"><div class="kpi-label" style="margin-top:0;">'
            "<strong>What this is not</strong></div>"
            '<div class="small">Not a comparison of all SL candidates — only the '
            "selected model was ever scored on the test split; the other candidates’ "
            "validation numbers are in the Model selection tab. And not a "
            "controller evaluation: no signal acts on these predictions here. "
            "Controller outcomes on the reserved held-out seeds (7000–7003) are in "
            "Results.</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="note"><strong>Why only the selected model is on this path:</strong> '
            "model selection was frozen on validation before the single test "
            "evaluation. Scoring the other candidates on the test split would leak "
            "test data into selection, so their test numbers do not exist and are "
            "not shown. Forecast judges the predictor; Results judges the "
            "controllers — two different evaluations, never pooled.</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Pick a held-out sample")
        st.caption(
            "Filter the 120-row feature sample by scenario, seed and approach, then "
            "choose the exact row. The scatter and histogram below always show the "
            "full 4,800-row test split."
        )
        selected = _sample_picker(sample)

        metric_cols = st.columns(4)
        if selected is not None:
            actual = float(selected["actual"])
            predicted = float(selected["prediction"])
            error = predicted - actual
            metric_cols[0].metric("Actual count", f"{actual:.0f} veh")
            metric_cols[1].metric("Predicted count", f"{predicted:.1f} veh")
            metric_cols[2].metric("Signed error", f"{error:+.1f} veh")
            metric_cols[3].metric(
                "Abs error",
                f"{abs(error):.1f} veh",
                help="The selected row's absolute error; the model card shows the full-split MAE.",
            )
        else:
            for col, label in zip(
                metric_cols,
                ["Actual count", "Predicted count", "Signed error", "Abs error"],
            ):
                col.metric(label, "—")

        left, right = st.columns([1.15, 1])
        with left:
            st.markdown("### Predicted versus actual")
            st.plotly_chart(
                _scatter(predictions, selected),
                width="stretch",
                config={"displayModeBar": False},
            )
        with right:
            st.markdown("### Full-test model card")
            if metrics:
                st.markdown(
                    '<div class="kpi-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));">'
                    f'<div class="kpi"><div class="kpi-value">{metrics.get("mae", 0):.2f}</div>'
                    '<div class="kpi-label">MAE (vehicles)</div></div>'
                    f'<div class="kpi"><div class="kpi-value">{metrics.get("rmse", 0):.2f}</div>'
                    '<div class="kpi-label">RMSE (vehicles)</div></div>'
                    f'<div class="kpi"><div class="kpi-value">{metrics.get("r2", 0):.3f}</div>'
                    '<div class="kpi-label">R² on the test split</div></div>'
                    f'<div class="kpi"><div class="kpi-value">{int(metrics.get("n", 0)):,}</div>'
                    '<div class="kpi-label">Test rows</div></div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Model metrics are not available.")

        st.markdown("### Error distribution")
        st.plotly_chart(
            _histogram(predictions),
            width="stretch",
            config={"displayModeBar": False},
        )

    with features_tab:
        st.markdown("### The exact feature row")
        st.caption(
            "The hybrid controller builds this same F4 frame from a rolling 300 s "
            "observation history, then asks the frozen predictor for four approach counts."
        )
        if selected is not None:
            groups = _feature_groups(feature_columns)
            group_tabs = st.tabs(list(groups))
            for group_tab, (group, columns) in zip(group_tabs, groups.items()):
                with group_tab:
                    rows = [
                        [column, f"{float(selected[column]):.4f}", group]
                        for column in columns
                    ]
                    st.markdown(
                        html_table(
                            ["Feature", "Value", "Group"],
                            rows,
                            numeric_from=1,
                            text_columns=(2,),
                            scroll=True,
                        ),
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("Select a sample row to inspect its features.")

    with models_tab:
        _sl_selection_section()
        st.markdown(
            '<div class="note"><strong>How the hybrid uses this:</strong> the four '
            "predicted approach counts become the last four values of the S0P input. "
            "RL-only uses S0 and never sees the forecast. If the forecast is noisy, "
            "the hybrid inherits that noise at every decision.</div>",
            unsafe_allow_html=True,
        )