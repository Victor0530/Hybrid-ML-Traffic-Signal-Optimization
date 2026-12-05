from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("traci")

from src.evaluation.aggregate_results import (
    load_runs,
    markdown_tables,
    paired_table,
    parse_run_spec,
    scenario_table,
    summary_table,
)


def _cells(label: str, offset: float = 0.0) -> pd.DataFrame:
    rows = []
    for scenario in ("low", "medium"):
        for seed in (42, 43):
            rows.append(
                {
                    "controller": label,
                    "scenario": scenario,
                    "seed": seed,
                    "mean_queue_total": 10.0 + offset,
                    "mean_waiting_total": 100.0 + offset,
                    "mean_travel_time_s": 50.0 + offset,
                    "throughput_veh_per_h": 1000.0 + offset,
                    "total_reward": -500.0 - offset,
                }
            )
    return pd.DataFrame(rows)


def test_parse_run_spec() -> None:
    assert parse_run_spec("rl_only=results/final/rl") == ("rl_only", Path("results/final/rl"))
    with pytest.raises(ValueError):
        parse_run_spec("missing-separator")


def test_summary_and_scenario_tables() -> None:
    cells = pd.concat([_cells("fixed"), _cells("hybrid", offset=1.0)], ignore_index=True)
    summary = summary_table(cells)
    assert set(summary["controller"]) == {"fixed", "hybrid"}
    fixed = summary.set_index("controller").loc["fixed"]
    assert fixed["mean_queue_total_mean"] == pytest.approx(10.0)
    assert fixed["mean_queue_total_std"] == pytest.approx(0.0)

    scenarios = scenario_table(cells)
    assert len(scenarios) == 4
    assert scenarios["mean_queue_total_mean"].notna().all()


def test_load_runs_averages_duplicate_cells(tmp_path: Path) -> None:
    first = _cells("hybrid", offset=0.0)
    second = _cells("hybrid", offset=2.0)
    first.to_csv(tmp_path / "eval_a.csv", index=False)
    second.to_csv(tmp_path / "eval_b.csv", index=False)
    cells = load_runs([f"hybrid={tmp_path}"])
    assert len(cells) == 4
    assert set(cells["n_runs"]) == {2}
    assert cells["mean_queue_total"].iloc[0] == pytest.approx(11.0)


def test_paired_table_uses_reference() -> None:
    cells = pd.concat([_cells("fixed"), _cells("rl_only", offset=-1.0)], ignore_index=True)
    paired = paired_table(cells, reference="fixed", all_pairs=False)
    assert set(paired["controller"]) == {"rl_only"}
    overall = paired[(paired["scope"] == "all") & (paired["metric"] == "mean_queue_total")]
    assert overall["mean_diff"].iloc[0] == pytest.approx(-1.0)
    assert overall["n_cells"].iloc[0] == 4


def test_paired_table_generates_all_controller_pairs() -> None:
    cells = pd.concat(
        [
            _cells("fixed"),
            _cells("actuated", offset=-1.0),
            _cells("hybrid", offset=-2.0),
            _cells("rl_only", offset=-3.0),
        ],
        ignore_index=True,
    )
    paired = paired_table(cells)
    pairs = set(zip(paired["controller"], paired["reference"]))
    assert pairs == {
        ("actuated", "fixed"),
        ("actuated", "hybrid"),
        ("actuated", "rl_only"),
        ("hybrid", "fixed"),
        ("rl_only", "fixed"),
        ("hybrid", "rl_only"),
    }


def test_markdown_tables_include_controller_and_paired_rows() -> None:
    cells = pd.concat([_cells("fixed"), _cells("hybrid", offset=-1.0)], ignore_index=True)
    text = markdown_tables(summary_table(cells), scenario_table(cells), paired_table(cells))
    assert "Overall controller comparison" in text
    assert "hybrid - fixed" in text
    assert "Queue" in text
    assert "Paired comparisons" in text
