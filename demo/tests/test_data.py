from __future__ import annotations

import math

from demo.config import CONTROLLER_ORDER
from demo.data import (
    load_feature_sample,
    load_forecast_metrics,
    load_paired,
    load_summary,
    paired_row,
    percent_change,
    replay_path,
)


def test_summary_has_the_four_final_controllers():
    frame = load_summary()
    assert list(frame["controller"].astype(str)) == list(CONTROLLER_ORDER)
    assert len(frame) == 4


def test_rl_only_is_numerically_best_on_queue():
    queue = {
        controller: float(
            load_summary()
            .loc[load_summary()["controller"].astype(str) == controller, "mean_queue_total_mean"]
            .iloc[0]
        )
        for controller in CONTROLLER_ORDER
    }
    assert queue["rl_only"] == min(queue.values())


def test_percent_change_is_negative_for_rl_only_vs_fixed():
    change = percent_change("rl_only", "fixed", "mean_queue_total")
    assert math.isfinite(change)
    assert change < -20.0


def test_paired_row_exists_for_hybrid_vs_rl_only():
    row = paired_row("hybrid", "rl_only", "mean_travel_time_s")
    assert row is not None
    assert float(row["mean_diff"]) > 0.0
    assert 0.0 <= float(row["wilcoxon_p"]) <= 1.0


def test_forecast_assets_cover_the_full_test_split():
    metrics = load_forecast_metrics()
    assert metrics["n"] == 4800
    assert metrics["feature_set"] == "F4"
    assert metrics["feature_count"] == 41
    assert abs(float(metrics["mae"]) - 4.297210239221652) < 1e-6
    sample = load_feature_sample()
    assert 1 <= len(sample) <= 120
    assert "prediction" in sample
    assert "actual" in sample


def test_replay_path_uses_a_demo_seed_and_compact_suffix():
    path = replay_path("hybrid", "medium", 9001, 300)
    assert path.name.startswith("hybrid_medium_9001_300")
    assert path.name.endswith((".json", ".json.gz"))


def test_paired_table_has_six_controller_pairs():
    frame = load_paired()
    pairs = frame.loc[frame["scope"] == "all", ["controller", "reference"]].drop_duplicates()
    assert len(pairs) == 6
