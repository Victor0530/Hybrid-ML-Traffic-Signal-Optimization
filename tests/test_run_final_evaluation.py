from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from experiments.run_final_evaluation import (
    DEFAULT_CONFIG,
    STAGES,
    eval_files,
    load_config,
    parse_args,
    project_path,
    supervised_test_path,
    run_sl_test,
)


def _config(tmp_path: Path) -> dict:
    return {
        "scenarios": ["medium"],
        "seeds": [7000],
        "duration": 3600,
        "reference": "fixed",
        "supervised": {
            "model": "xgboost",
            "feature_set": "F4",
            "predictor": str(tmp_path / "predictor.joblib"),
            "output_dir": str(tmp_path / "metrics"),
        },
        "controllers": {
            "fixed": {"agent": "fixed", "output_dir": str(tmp_path / "fixed")},
            "actuated": {
                "agent": "actuated",
                "output_dir": str(tmp_path / "actuated"),
            },
            "rl_only": {
                "agent": "dqn",
                "checkpoint": str(tmp_path / "rl"),
                "state": "S0",
                "output_dir": str(tmp_path / "rl_only"),
            },
            "hybrid": {
                "agent": "hybrid_dqn_s0_predictions",
                "checkpoint": str(tmp_path / "hybrid"),
                "state": "S0P",
                "output_dir": str(tmp_path / "hybrid"),
            },
        },
        "aggregate": {
            "output_dir": str(tmp_path / "final"),
            "learning_curves": str(tmp_path / "curves.csv"),
        },
    }


def test_load_config_requires_final_mapping(tmp_path: Path) -> None:
    path = tmp_path / "final.yaml"
    path.write_text(yaml.safe_dump({"final": _config(tmp_path)}), encoding="utf-8")
    assert load_config(path)["seeds"] == [7000]

    path.write_text(yaml.safe_dump({"wrong": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="top-level 'final'"):
        load_config(path)


def test_parse_args_defaults_to_all_stages() -> None:
    args = parse_args([])
    assert args.stage == "all"
    assert args.overwrite is False
    assert args.skip_tests is False


def test_eval_files_are_recursive(tmp_path: Path) -> None:
    nested = tmp_path / "seed5000" / "dqn"
    nested.mkdir(parents=True)
    (nested / "eval_20260101T000000Z.csv").write_text("metric\n", encoding="utf-8")
    (nested / "summary.json").write_text("{}", encoding="utf-8")
    assert [path.name for path in eval_files(tmp_path)] == ["eval_20260101T000000Z.csv"]


def test_supervised_test_path_and_overwrite_guard(tmp_path: Path) -> None:
    config = _config(tmp_path)
    path = supervised_test_path(config)
    assert path == tmp_path / "metrics" / "F4" / "xgboost_test.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Refusing to rerun"):
        run_sl_test(config, overwrite=True)


def test_project_path_leaves_absolute_paths_alone(tmp_path: Path) -> None:
    assert project_path(tmp_path) == tmp_path


def test_final_config_matches_the_delivered_contract() -> None:
    config = load_config(DEFAULT_CONFIG)

    assert set(config["controllers"]) == {"fixed", "actuated", "rl_only", "hybrid"}
    assert config["supervised"]["model"] == "xgboost"
    assert config["supervised"]["feature_set"] == "F4"
    assert (
        config["supervised"]["predictor"]
        == "models/sl/F4/xgboost/predictor.joblib"
    )
    assert config["seeds"] == [7000, 7001, 7002, 7003]
    assert (
        config["controllers"]["hybrid"]["agent"]
        == "hybrid_dqn_s0_predictions"
    )
    assert config["controllers"]["hybrid"]["state"] == "S0P"
    assert (
        config["controllers"]["hybrid"]["checkpoint"]
        == "models/rl/hybrid/hybrid_dqn_s0_predictions/medium_seed1042"
    )
    assert config["controllers"]["rl_only"]["agent"] == "dqn"
    assert config["controllers"]["rl_only"]["state"] == "S0"
    assert config["controllers"]["rl_only"]["checkpoint"] == "models/rl/final_rl_only"
    assert "final-actuated" in STAGES


def test_max_red_guard_is_non_binding_under_final_environment_settings() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "configs" / "rl.yaml").open("r", encoding="utf-8") as handle:
        environment = yaml.safe_load(handle)["environment"]
    with (root / "configs" / "rl_agents.yaml").open("r", encoding="utf-8") as handle:
        agents = yaml.safe_load(handle)

    # The environment checks the cap on the 15 s decision grid, so the held
    # green can overshoot max_green by one decision, then add the longest
    # through-to-through clearance (yellow + protected left + left yellow).
    longest_clearance = (
        2 * float(environment["yellow_seconds"])
        + float(environment["left_clearance_seconds"])
    )
    upper_bound = (
        float(environment["max_green"])
        + float(environment["decision_interval"])
        + longest_clearance
    )
    assert upper_bound < 120.0

    guarded_agents = (
        "dqn",
        "double_dqn",
        "hybrid_dqn",
        "q_learning",
        "sarsa",
        "reinforce",
        "longest_queue_first",
    )
    for agent in guarded_agents:
        assert float(agents[agent]["max_red"]) > upper_bound, agent
