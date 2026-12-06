"""Forecast view: a frozen XGBoost/F4 prediction and its feature row."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demo.config import FORECAST_FEATURES_PATH, FORECAST_PREDICTIONS_PATH
from demo.data import load_feature_sample, load_forecast_metrics, load_forecast_predictions
from demo.theme import badge


META_COLUMNS = {
    "run_id",
    "scenario",
    "seed",
    "simulation_time",
    "direction",
    "actual",
    "prediction",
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


def _feature_table(row: pd.Series, columns: list[str], group: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Feature": columns,
            "Value": [f"{float(row[column]):.4f}" for column in columns],
            "Group": group,
        }
    )


def _scatter(predictions: pd.DataFrame, selected: pd.Series) -> go.Figure:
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
        font={"color": "#E6EDF3"},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        xaxis_title="Actual vehicle count (300 s ahead)",
        yaxis_title="Predicted count",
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
        font={"color": "#E6EDF3"},
        bargap=0.05,
        xaxis_title="Signed error (predicted − actual)",
        yaxis_title="Rows",
    )
    figure.update_xaxes(gridcolor="rgba(139,152,165,0.10)")
    figure.update_yaxes(gridcolor="rgba(139,152,165,0.10)")
    return figure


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

    st.markdown(
        f"{badge('frozen test split', 'replay')} "
        '<span class="small">XGBoost / F4, 41 features, 300 s horizon at 5 s '
        "sampling. Predictions are generated once from the frozen model; this "
        "page does no fitting.</span>",
        unsafe_allow_html=True,
    )

    options = list(range(len(sample)))
    representative = sample[
        (sample["actual"] >= 10)
        & ((sample["prediction"] - sample["actual"]).abs() <= 4)
    ]
    default_index = int(representative.index[0]) if len(representative) else 0
    selected_index = st.selectbox(
        "Held-out sample",
        options=options,
        index=default_index,
        format_func=lambda index: (
            f"{sample.iloc[index]['run_id']} · t={sample.iloc[index]['simulation_time']:.0f}s "
            f"· {sample.iloc[index]['direction']}"
        ),
        key="forecast_sample",
    )
    selected = sample.iloc[int(selected_index)]
    actual = float(selected["actual"])
    predicted = float(selected["prediction"])
    error = predicted - actual

    metric_cols = st.columns(4)
    metric_cols[0].metric("Actual count", f"{actual:.0f} veh")
    metric_cols[1].metric("Predicted count", f"{predicted:.1f} veh")
    metric_cols[2].metric("Signed error", f"{error:+.1f} veh")
    metric_cols[3].metric(
        "Abs error",
        f"{abs(error):.1f} veh",
        help="The selected row's absolute error; the model card shows the full-split MAE.",
    )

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

    st.markdown("### The exact feature row")
    st.caption(
        "The hybrid controller builds this same F4 frame from a rolling 300 s "
        "observation history, then asks the frozen predictor for four approach counts."
    )
    groups = _feature_groups(feature_columns)
    tabs = st.tabs(list(groups))
    for tab, (group, columns) in zip(tabs, groups.items()):
        with tab:
            st.dataframe(
                _feature_table(selected, columns, group),
                hide_index=True,
                width="stretch",
            )

    st.markdown(
        '<div class="note"><strong>How the hybrid uses this:</strong> the four '
        "predicted approach counts become the last four values of the S2 state. "
        "RL-only uses S0 and never sees the forecast. If the forecast is noisy, "
        "the hybrid inherits that noise at every decision.</div>",
        unsafe_allow_html=True,
    )
