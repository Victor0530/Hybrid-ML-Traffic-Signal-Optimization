"""Tests for the M4 learning-curve helpers (no SUMO, no training logs needed)."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.analysis.rl_learning_curves import (
    convergence_episode,
    convergence_table,
    latest_per_seed,
    load_training_logs,
    seed_from_path,
    smoothed_curves,
)


def test_seed_from_path_parses_training_log_names(tmp_path) -> None:
    assert seed_from_path(tmp_path / "train_medium_seed542_20261128T103148Z.csv") == 542
    with pytest.raises(ValueError):
        seed_from_path(tmp_path / "eval_medium_20261128T103148Z.csv")


def test_latest_per_seed_keeps_newest_file(tmp_path) -> None:
    old = tmp_path / "train_medium_seed42_20260101T000000Z.csv"
    new = tmp_path / "train_medium_seed42_20260102T000000Z.csv"
    other = tmp_path / "train_medium_seed542_20260101T000000Z.csv"
    for path in (old, new, other):
        path.write_text("episode\n0\n", encoding="utf-8")
    os.utime(old, (1_700_000_000, 1_700_000_000))
    os.utime(new, (1_700_100_000, 1_700_100_000))
    os.utime(other, (1_700_000_000, 1_700_000_000))

    kept = latest_per_seed([old, new, other])
    assert kept == [new, other]


def _logs() -> pd.DataFrame:
    rows = []
    for seed, offset in ((1, 0.0), (2, 2.0)):
        for episode in range(4):
            rows.append(
                {
                    "episode": episode,
                    "mean_queue_total": offset + episode + 1.0,
                    "mean_waiting_total": 2.0 * (offset + episode + 1.0),
                    "total_reward": -10.0 * (offset + episode + 1.0),
                    "training_seed": seed,
                    "state": "S1",
                }
            )
    return pd.DataFrame(rows)


def test_smoothed_curves_average_seeds_after_rolling_mean() -> None:
    curves = smoothed_curves(_logs(), "mean_queue_total", window=2)

    assert set(curves["metric"]) == {"mean_queue_total"}
    first = curves[curves["episode"] == 0].iloc[0]
    assert first["mean"] == pytest.approx(2.0)  # mean of 1.0 and 3.0
    assert first["std"] == pytest.approx(2**0.5)
    assert first["n"] == 2

    third = curves[curves["episode"] == 2].iloc[0]
    # seed 1 rolling mean of episodes 2 and 3 -> 2.5; seed 2 -> 4.5
    assert third["mean"] == pytest.approx(3.5)

    with pytest.raises(ValueError):
        smoothed_curves(_logs(), "mean_queue_total", window=0)
    with pytest.raises(KeyError):
        smoothed_curves(_logs(), "missing_metric")


def test_convergence_episode_reports_last_excursion() -> None:
    assert convergence_episode([5.0] * 20, window=5) == 0

    values = [10.0] * 30 + [0.0] * 50
    # window 5: smoothed points at 30..33 are 8, 6, 4, 2; index 34 is 0.
    assert convergence_episode(values, window=5, tail=50) == 34

    with pytest.raises(ValueError):
        convergence_episode([], window=5)
    with pytest.raises(ValueError):
        convergence_episode([1.0, 2.0], window=0)


def test_convergence_table_adds_cross_seed_spread() -> None:
    table = convergence_table(_logs(), window=2, tail=2)

    assert len(table) == 6  # 3 metrics x 2 seeds
    queue = table[table["metric"] == "mean_queue_total"]
    assert queue["episodes"].tolist() == [4, 4]
    assert queue["seed_mean"].iloc[0] == pytest.approx(4.5)
    assert queue["seed_std"].iloc[0] == pytest.approx(2**0.5)
    assert table[table["metric"] == "missing_metric"].empty


def test_load_training_logs_tags_state_and_seed(tmp_path) -> None:
    logs = _logs()
    for seed in (42, 542):
        part = logs[logs["training_seed"] == (1 if seed == 42 else 2)]
        part.drop(columns=["training_seed", "state"]).assign(seed=seed).to_csv(
            tmp_path / f"train_medium_seed{seed}_20261128T103148Z.csv", index=False
        )

    logs = load_training_logs(tmp_path, "S0")
    assert sorted(logs["training_seed"].unique()) == [42, 542]
    assert set(logs["state"]) == {"S0"}
    assert len(logs) == 8

    with pytest.raises(FileNotFoundError):
        load_training_logs(tmp_path / "missing", "S0")
