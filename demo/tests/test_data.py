from __future__ import annotations

import hashlib
import math

import pandas as pd

from demo.config import (
    ASSETS_DIR,
    CONTROLLER_ORDER,
    DEMO_SEEDS,
    MANIFEST_PATH,
    RESERVED_SEEDS,
)
from demo.data import (
    best_controllers,
    load_feature_sample,
    load_forecast_metrics,
    load_manifest,
    load_paired,
    load_replay,
    load_rl_selection,
    load_rl_selection_by_scenario,
    load_rl_selection_paired,
    load_sl_selection,
    load_summary,
    pair_lookup,
    paired_row,
    percent_change,
    replay_available,
    replay_missing_reason,
    replay_path,
    rl_selection_paired_row,
    rl_selection_scenario_value,
)


def test_summary_has_the_four_final_controllers():
    frame = load_summary()
    assert list(frame["controller"].astype(str)) == list(CONTROLLER_ORDER)
    assert len(frame) == 4


def test_hybrid_is_numerically_best_on_queue():
    frame = load_summary()
    queue = {
        controller: float(
            frame.loc[frame["controller"].astype(str) == controller, "mean_queue_total_mean"]
            .iloc[0]
        )
        for controller in CONTROLLER_ORDER
    }
    assert queue["hybrid"] == min(queue.values())
    assert queue["hybrid"] < queue["rl_only"] < queue["actuated"] < queue["fixed"]


def test_percent_change_is_negative_for_rl_only_vs_fixed():
    change = percent_change("rl_only", "fixed", "mean_queue_total")
    assert math.isfinite(change)
    assert change < -20.0


def test_percent_change_is_negative_for_hybrid_vs_fixed():
    change = percent_change("hybrid", "fixed", "mean_waiting_total")
    assert math.isfinite(change)
    assert change < -25.0


def test_paired_row_exists_for_hybrid_vs_rl_only():
    row = paired_row("hybrid", "rl_only", "mean_travel_time_s")
    assert row is not None
    assert float(row["mean_diff"]) < 0.0
    assert int(row["a_better_cells"]) == 11
    assert int(row["n_cells"]) == 20
    assert 0.0 <= float(row["wilcoxon_p"]) <= 1.0
    assert abs(float(row["wilcoxon_p"]) - 0.044769287109375) < 1e-12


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


# ---- Model-selection snapshots -----------------------------------------------


def test_sl_selection_matches_the_frozen_validation_values():
    frame = load_sl_selection()
    assert len(frame) == 12
    selected = frame.loc[frame["status"] == "selected"]
    assert len(selected) == 1
    row = selected.iloc[0]
    assert row["model"] == "xgboost"
    assert row["variant"] == "tuned"
    # Exact measured value from results/sl/metrics/F4/summary.csv.
    assert abs(float(row["val_mae"]) - 4.869046464500328) < 1e-9
    statuses = set(frame["status"])
    assert statuses == {"selected", "validation_only", "blend_not_selected"}
    for model in ("ridge", "decision_tree", "random_forest", "persistence", "knn", "mlp"):
        assert model in set(frame["model"])


def test_sl_selection_blend_ci_is_measured():
    frame = load_sl_selection().set_index("model")
    blend = frame.loc["blend_hgb_xgb_weighted"]
    assert blend["status"] == "blend_not_selected"
    assert abs(float(blend["paired_mae_diff_vs_selected"]) - (-0.005782281830450486)) < 1e-9
    assert float(blend["paired_ci_low"]) < 0.0 < float(blend["paired_ci_high"])


def test_rl_selection_marks_the_selected_controllers_and_keeps_measured_means():
    frame = load_rl_selection().set_index("controller")
    assert set(frame.index) == {
        "fixed",
        "q_learning",
        "q_learning_s0",
        "dqn_s0",
        "dqn_s1",
        "double_dqn",
        "double_dqn_s0",
        "sarsa",
        "reinforce",
        "longest_queue_first",
        "hybrid_s2",
        "s0p_dqn",
    }
    assert frame.loc["dqn_s0", "status"] == "selected_rl_only"
    assert frame.loc["s0p_dqn", "status"] == "selected_hybrid"
    assert frame.loc["hybrid_s2", "status"] == "previous_hybrid"
    assert frame.loc["fixed", "status"] == "reference"
    for controller in (
        "q_learning",
        "q_learning_s0",
        "dqn_s1",
        "double_dqn",
        "double_dqn_s0",
        "sarsa",
        "reinforce",
        "longest_queue_first",
    ):
        assert frame.loc[controller, "status"] == "validation_only"
    assert abs(float(frame.loc["dqn_s0", "mean_queue_total"]) - 15.888124999999999) < 1e-9
    assert abs(float(frame.loc["q_learning", "mean_waiting_total"]) - 521.0946527777778) < 1e-9
    assert abs(float(frame.loc["double_dqn_s0", "mean_queue_total"]) - 15.637222222222223) < 1e-9
    assert abs(float(frame.loc["sarsa", "mean_waiting_total"]) - 452.94666666666666) < 1e-9
    # S0P: three-seed mean of the stored 20-cell validation evaluations.
    assert abs(float(frame.loc["s0p_dqn", "mean_queue_total"]) - 15.479236111111112) < 1e-9
    assert abs(float(frame.loc["s0p_dqn", "mean_waiting_total"]) - 326.5729166666667) < 1e-9
    assert abs(float(frame.loc["s0p_dqn", "mean_travel_time_s"]) - 115.42280241233931) < 1e-9
    assert abs(float(frame.loc["s0p_dqn", "throughput_veh_per_h"]) - 1997.35) < 1e-9
    assert abs(float(frame.loc["s0p_dqn", "total_reward"]) - (-11552.766666666668)) < 1e-9
    # The previous S1P (formerly S2) hybrid values remain available.
    assert abs(float(frame.loc["hybrid_s2", "mean_queue_total"]) - 17.28284722222222) < 1e-9
    assert abs(float(frame.loc["hybrid_s2", "mean_waiting_total"]) - 349.93423611111115) < 1e-9


def test_rl_selection_paired_and_by_scenario_values():
    row = rl_selection_paired_row("dqn_s0", "dqn_s1", "mean_queue_total")
    assert row is not None
    assert abs(float(row["mean_diff"]) - (-1.2531250000000007)) < 1e-9
    assert float(row["wilcoxon_p"]) < 0.05
    s0_uneven = rl_selection_scenario_value("dqn_s0", "uneven", "mean_queue_total")
    s1_uneven = rl_selection_scenario_value("dqn_s1", "uneven", "mean_queue_total")
    assert abs(s0_uneven - 13.410) < 0.001
    assert s0_uneven < s1_uneven
    assert len(load_rl_selection_paired()) == 35
    assert len(load_rl_selection_by_scenario()) == 25


def test_best_controllers_follow_the_metric_direction():
    assert best_controllers("mean_travel_time_s") == ["hybrid"]
    assert best_controllers("mean_queue_total") == ["hybrid"]
    assert best_controllers("mean_waiting_total") == ["hybrid"]
    assert best_controllers("throughput_veh_per_h") == ["rl_only"]


def test_pair_lookup_reverses_a_stored_direction():
    forward = pair_lookup("hybrid", "rl_only", "mean_travel_time_s")
    reverse = pair_lookup("rl_only", "hybrid", "mean_travel_time_s")
    assert forward is not None and reverse is not None
    assert not forward["reversed"] and reverse["reversed"]
    assert abs(forward["mean_diff"] - (-1.16)) < 0.001
    assert abs(reverse["mean_diff"] + forward["mean_diff"]) < 1e-9
    assert abs(reverse["ci_low"] + forward["ci_high"]) < 1e-9
    assert abs(reverse["ci_high"] + forward["ci_low"]) < 1e-9
    assert forward["better_cells"] == 11
    assert reverse["better_cells"] == forward["n_cells"] - forward["better_cells"]
    assert reverse["wilcoxon_p"] == forward["wilcoxon_p"]
    assert pair_lookup("fixed", "fixed", "mean_travel_time_s") is None


# ---- Replay coverage ----------------------------------------------------------


def test_replay_coverage_matrix():
    for controller in CONTROLLER_ORDER:
        for seed in DEMO_SEEDS:
            assert replay_available(controller, "medium", seed, 300)
        assert replay_available(controller, "medium", 9001, 600)
        for seed in (9002, 9003, 9004):
            assert not replay_available(controller, "medium", seed, 600)
        assert not replay_available(controller, "high", 9001, 300)


def test_replay_missing_reason_names_the_combination():
    reason = replay_missing_reason("hybrid", "medium", 9002, 600)
    assert "Hybrid DQN — S0 + predictions" in reason
    assert "9002" in reason and "600" in reason
    assert "9001–9004" in reason


def test_default_combination_has_a_replay_with_frames_and_summary():
    payload = load_replay("hybrid", "medium", 9001, 300)
    assert payload is not None
    assert payload["label"] == "Hybrid DQN — S0 + predictions"
    assert len(payload["frames"]) == 300
    assert payload["summary"]["mean_travel_time_s"] > 0
    assert payload["seed"] == 9001


# ---- Asset integrity and seed guard -------------------------------------------


def test_archived_pre_redesign_result_is_present_and_separate():
    archive = ASSETS_DIR / "results" / "before_state_redesign" / "final_summary.csv"
    assert archive.is_file()
    frame = pd.read_csv(archive).set_index("controller")
    assert abs(float(frame.loc["hybrid", "mean_queue_total_mean"]) - 17.3879) < 0.001
    assert abs(float(frame.loc["hybrid", "mean_waiting_total_mean"]) - 360.1242) < 0.001
    assert abs(float(frame.loc["hybrid", "mean_travel_time_s_mean"]) - 120.5465) < 0.001
    current = load_summary().set_index("controller")
    assert abs(float(current.loc["hybrid", "mean_queue_total_mean"]) - 15.217708333333334) < 1e-9


def test_manifest_lists_every_asset_with_a_matching_checksum():
    manifest = load_manifest()
    assert manifest["demo_seeds"] == list(DEMO_SEEDS)
    listed = {entry["path"] for entry in manifest["files"]}
    on_disk = {
        path.relative_to(ASSETS_DIR).as_posix()
        for path in ASSETS_DIR.rglob("*")
        if path.is_file() and path != MANIFEST_PATH
    }
    assert listed == on_disk
    for entry in manifest["files"]:
        path = ASSETS_DIR / entry["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == entry["sha256"], entry["path"]


def test_no_reserved_seeds_in_any_curated_asset():
    reserved = {str(seed) for seed in RESERVED_SEEDS}
    for path in ASSETS_DIR.rglob("*.csv"):
        frame = pd.read_csv(path)
        if "seed" in frame.columns:
            assert not set(frame["seed"].astype(str)) & reserved, path
        for column in frame.columns:
            if frame[column].dtype == object:
                assert not set(frame[column].astype(str)) & reserved, (path, column)
    for path in ASSETS_DIR.rglob("*.json*"):
        if path.name == "MANIFEST.json":
            continue  # reserved seeds appear only as the documented guard list
        text = path.read_text(encoding="utf-8") if path.suffix == ".json" else None
        if text is not None:
            for seed in reserved:
                assert f'"seed": {seed}' not in text, path
    for path in (ASSETS_DIR / "replays").glob("*.json.gz"):
        parts = path.stem.split("_")
        assert int(parts[-2]) in DEMO_SEEDS, path
