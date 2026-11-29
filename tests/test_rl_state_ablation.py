"""Tests for the M4 S0/S1 state-ablation aggregation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.rl_state_ablation import (
    METRICS,
    cell_means,
    load_state_evaluations,
    scenario_summary,
    state_summary,
    training_seed_from_path,
)


def _runs() -> pd.DataFrame:
    rows = []
    for state in ("S0", "S1"):
        for scenario in ("low", "high"):
            for seed in (42, 43):
                for training_seed, offset in ((1, 0.0), (2, 2.0)):
                    rows.append(
                        {
                            "state": state,
                            "scenario": scenario,
                            "seed": seed,
                            "training_seed": training_seed,
                            "mean_queue_total": offset + (1.0 if state == "S0" else 3.0),
                            "mean_waiting_total": offset + 10.0,
                            "mean_travel_time_s": offset + 20.0,
                            "throughput_veh_per_h": offset + 100.0,
                            "total_reward": offset - 50.0,
                        }
                    )
    return pd.DataFrame(rows)


def test_training_seed_from_path() -> None:
    assert training_seed_from_path(Path("results/seed542/dqn/eval.csv")) == 542
    with pytest.raises(ValueError, match="No training seed"):
        training_seed_from_path(Path("results/dqn/eval.csv"))


def test_cell_means_average_training_seeds() -> None:
    cells = cell_means(_runs())
    assert len(cells) == 2 * 2 * 2
    cell = cells[
        (cells["state"] == "S0")
        & (cells["scenario"] == "low")
        & (cells["seed"] == 42)
    ].iloc[0]
    assert cell["mean_queue_total"] == pytest.approx(2.0)
    assert cell["mean_waiting_total"] == pytest.approx(11.0)
    assert cell["n_training_seeds"] == 2


def test_state_and_scenario_summaries() -> None:
    cells = cell_means(_runs())
    states = state_summary(cells).set_index("state")
    assert states.loc["S0", "mean_queue_total_mean"] == pytest.approx(2.0)
    assert states.loc["S1", "mean_queue_total_mean"] == pytest.approx(4.0)
    assert states.loc["S0", "mean_queue_total_std"] == pytest.approx(0.0)

    scenarios = scenario_summary(cells)
    assert set(scenarios["scenario"]) == {"low", "high"}
    assert len(scenarios) == 4


def test_load_state_evaluations_tags_seed_and_state(tmp_path: Path) -> None:
    for training_seed in (42, 542):
        directory = tmp_path / f"seed{training_seed}" / "dqn"
        directory.mkdir(parents=True)
        frame = pd.DataFrame(
            {
                "scenario": ["low", "high"],
                "seed": [42, 43],
                **{metric: [1.0, 2.0] for metric in METRICS},
            }
        )
        frame.to_csv(directory / "eval_20260101T000000Z.csv", index=False)

    runs = load_state_evaluations(tmp_path, "s0")
    assert set(runs["state"]) == {"S0"}
    assert set(runs["training_seed"]) == {42, 542}
    assert len(runs) == 4


def test_load_state_evaluations_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_state_evaluations(tmp_path, "S0")
    with pytest.raises(ValueError, match="Unknown state"):
        load_state_evaluations(tmp_path, "S9")
