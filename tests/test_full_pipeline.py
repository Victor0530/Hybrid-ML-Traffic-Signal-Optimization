from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from experiments.full_pipeline import (
    ArtifactPaths,
    CHECKPOINT_NAME,
    FINAL_OUTPUT_FILES,
    STAGES,
    check_outputs,
    install_checkpoint,
    main,
    parse_args,
    plan_stage,
    run_pipeline,
    selected_stages,
    validate_skip_training,
)


def _paths(tmp_path: Path) -> ArtifactPaths:
    return ArtifactPaths(
        predictor=tmp_path / "models" / "sl" / "F4" / "xgboost" / "predictor.joblib",
        rl_source=tmp_path / "models" / "rl" / "dqn" / "medium_seed1042",
        rl_final=tmp_path / "models" / "rl" / "final_rl_only",
        hybrid=tmp_path
        / "models"
        / "rl"
        / "hybrid"
        / "hybrid_dqn_s0_predictions"
        / "medium_seed1042",
        final_output=tmp_path / "results" / "final",
    )


def _touch_checkpoint(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CHECKPOINT_NAME).write_bytes(b"checkpoint")


def _touch_predictor(paths: ArtifactPaths) -> None:
    paths.predictor.parent.mkdir(parents=True, exist_ok=True)
    paths.predictor.write_bytes(b"predictor")


def _config(tmp_path: Path) -> dict:
    return {
        "final": {
            "scenarios": ["medium"],
            "seeds": [7000],
            "duration": 3600,
            "reference": "fixed",
            "supervised": {
                "model": "xgboost",
                "feature_set": "F4",
                "predictor": str(tmp_path / "sl" / "predictor.joblib"),
                "output_dir": str(tmp_path / "sl" / "metrics"),
            },
            "controllers": {
                "fixed": {"agent": "fixed", "output_dir": str(tmp_path / "fixed")},
                "actuated": {"agent": "actuated", "output_dir": str(tmp_path / "actuated")},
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
    }


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "final.yaml"
    path.write_text(yaml.safe_dump(_config(tmp_path)), encoding="utf-8")
    return path


def test_parse_args_defaults_to_the_full_pipeline() -> None:
    args = parse_args([])
    assert args.stage is None
    assert args.from_stage is None
    assert args.to_stage is None
    assert args.overwrite is False
    assert args.skip_training is False
    assert args.skip_integration is False
    assert args.dry_run is False


def test_selected_stages_supports_all_single_and_ranges() -> None:
    assert selected_stages(parse_args([])) == list(STAGES)
    assert selected_stages(parse_args(["--stage", "all"])) == list(STAGES)
    assert selected_stages(parse_args(["--stage", "data"])) == ["data"]
    assert selected_stages(
        parse_args(["--from-stage", "data", "--to-stage", "train-rl"])
    ) == ["data", "train-sl", "train-rl"]
    assert selected_stages(parse_args(["--from-stage", "final"])) == ["final", "verify"]


def test_selected_stages_rejects_conflicting_or_reversed_ranges() -> None:
    with pytest.raises(ValueError, match="not both"):
        selected_stages(parse_args(["--stage", "data", "--from-stage", "data"]))
    with pytest.raises(ValueError, match="comes after"):
        selected_stages(
            parse_args(["--from-stage", "train-hybrid", "--to-stage", "data"])
        )


def test_data_stage_skips_tests_and_forwards_overwrite(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    args = parse_args(["--stage", "data", "--overwrite"])
    actions = plan_stage("data", args, tmp_path, paths)
    assert len(actions) == 1
    assert actions[0].kind == "command"
    assert "experiments.prepare_data" in actions[0].command
    assert "--skip-tests" in actions[0].command
    assert "--overwrite" in actions[0].command


def test_final_stage_requires_artifacts_and_skips_duplicate_tests(
    tmp_path: Path,
) -> None:
    paths = _paths(tmp_path)
    args = parse_args(
        ["--stage", "final", "--overwrite", "--config", str(tmp_path / "final.yaml")]
    )
    actions = plan_stage("final", args, tmp_path, paths)
    assert [action.kind for action in actions] == ["require_final", "command"]
    command = actions[1].command
    assert "experiments.run_final_evaluation" in command
    assert "--stage" in command and "all" in command
    assert "--skip-tests" in command
    assert "--overwrite" in command


def test_sl_stage_skips_or_retrains_the_predictor(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    _touch_predictor(paths)

    assert [a.kind for a in plan_stage("train-sl", parse_args([]), tmp_path, paths)] == [
        "skip"
    ]

    actions = plan_stage(
        "train-sl", parse_args(["--overwrite"]), tmp_path, paths
    )
    assert [action.kind for action in actions] == ["command"]
    assert "src.supervised.train" in actions[0].command
    assert "--tune" in actions[0].command


def test_rl_stage_installs_an_existing_source_without_training(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    _touch_checkpoint(paths.rl_source)

    actions = plan_stage("train-rl", parse_args([]), tmp_path, paths)
    assert [action.kind for action in actions] == ["install"]
    assert actions[0].source == paths.rl_source
    assert actions[0].target == paths.rl_final


def test_rl_stage_trains_then_installs_when_source_is_missing(tmp_path: Path) -> None:
    paths = _paths(tmp_path)

    actions = plan_stage("train-rl", parse_args([]), tmp_path, paths)
    assert [action.kind for action in actions] == ["command", "install"]
    assert "--seed" in actions[0].command
    assert "1042" in actions[0].command
    assert "--state" in actions[0].command
    assert "S0" in actions[0].command


def test_rl_stage_skip_training_can_still_install_an_existing_source(
    tmp_path: Path,
) -> None:
    paths = _paths(tmp_path)
    _touch_checkpoint(paths.rl_source)

    actions = plan_stage(
        "train-rl", parse_args(["--skip-training"]), tmp_path, paths
    )
    assert [action.kind for action in actions] == ["install"]


def test_installed_artifacts_are_skipped_without_overwrite(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    _touch_predictor(paths)
    _touch_checkpoint(paths.rl_source)
    _touch_checkpoint(paths.rl_final)
    _touch_checkpoint(paths.hybrid)

    for stage in ("train-sl", "train-rl", "train-hybrid"):
        actions = plan_stage(stage, parse_args([]), tmp_path, paths)
        assert [action.kind for action in actions] == ["skip"], stage


def test_hybrid_stage_requires_the_predictor_before_training(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    actions = plan_stage("train-hybrid", parse_args([]), tmp_path, paths)
    assert [action.kind for action in actions] == ["require_predictor", "command"]
    command = actions[1].command
    assert "hybrid_dqn_s0_predictions" in command
    assert "--state" in command and "S0P" in command


def test_skip_training_validates_the_artifacts_it_needs(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_skip_training(
            parse_args(["--skip-training", "--overwrite"]), list(STAGES), paths
        )

    with pytest.raises(RuntimeError, match="SL predictor"):
        validate_skip_training(
            parse_args(["--skip-training"]), list(STAGES), paths
        )

    _touch_predictor(paths)
    _touch_checkpoint(paths.rl_source)
    validate_skip_training(
        parse_args(["--skip-training"]), ["train-rl"], paths
    )

    with pytest.raises(RuntimeError, match="Hybrid checkpoint"):
        validate_skip_training(
            parse_args(["--skip-training"]), ["train-hybrid"], paths
        )

    _touch_checkpoint(paths.hybrid)
    validate_skip_training(
        parse_args(["--skip-training"]), ["train-hybrid"], paths
    )


def test_dry_run_writes_nothing_and_never_calls_the_runner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path)
    calls: list[list[str]] = []

    def fail_runner(command, cwd, log):  # pragma: no cover - must not be called
        calls.append(list(command))
        raise AssertionError("dry run executed a command")

    code = main(
        ["--dry-run", "--stage", "data", "--config", str(config)],
        root=tmp_path,
        runner=fail_runner,
    )
    assert code == 0
    assert calls == []
    assert not (tmp_path / "results" / "pipeline").exists()
    output = capsys.readouterr().out
    assert "Pipeline dry run" in output
    assert "experiments.prepare_data" in output


def test_run_pipeline_writes_a_complete_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path)
    calls: list[list[str]] = []

    def fake_runner(command, cwd, log):
        calls.append(list(command))
        log.write("fake command output\n")

    code = run_pipeline(
        parse_args(["--stage", "data", "--config", str(config)]),
        root=tmp_path,
        runner=fake_runner,
    )
    assert code == 0
    assert len(calls) == 1
    assert "experiments.prepare_data" in calls[0]

    manifests = list((tmp_path / "results" / "pipeline").glob("*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["stages"] == ["data"]
    assert manifest["stage_records"][0]["status"] == "ok"


def test_install_checkpoint_replaces_the_target(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    _touch_checkpoint(paths.rl_source)
    (paths.rl_source / "extra.txt").write_text("metadata", encoding="utf-8")

    paths.rl_final.mkdir(parents=True)
    (paths.rl_final / "stale.txt").write_text("old", encoding="utf-8")

    install_checkpoint(paths.rl_source, paths.rl_final)
    assert (paths.rl_final / CHECKPOINT_NAME).is_file()
    assert (paths.rl_final / "extra.txt").read_text(encoding="utf-8") == "metadata"
    assert not (paths.rl_final / "stale.txt").exists()


def test_check_outputs_requires_non_empty_result_files(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.final_output.mkdir(parents=True)
    for name in FINAL_OUTPUT_FILES:
        (paths.final_output / name).write_text("content", encoding="utf-8")

    check_outputs(paths)

    (paths.final_output / "final_paired.csv").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="final_paired.csv"):
        check_outputs(paths)
