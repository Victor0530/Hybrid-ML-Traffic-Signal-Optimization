"""Run the complete project pipeline from data preparation to verification.

The pipeline is a thin, resumable wrapper around the existing entry points. It
does not reimplement simulation, training or aggregation:

``check -> data -> train-sl -> train-rl -> train-hybrid -> final -> verify``

The default run reuses valid raw runs, trains any missing selected artifacts,
evaluates the four controllers on the reserved held-out seeds, and runs the
tests. Model artifacts and final results are skipped unless ``--overwrite`` is
given; the data stage refreshes derived data from valid raw runs. The supervised
test split remains protected by ``run_final_evaluation`` and is never rerun.

Typical use from the project root::

    python -m experiments.full_pipeline
    python -m experiments.full_pipeline --dry-run
    python -m experiments.full_pipeline --skip-training
    python -m experiments.full_pipeline --from-stage data --to-stage train-rl
    python -m experiments.full_pipeline --stage verify --skip-integration
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence, TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Allow both ``python -m experiments.full_pipeline`` and
# ``python experiments/full_pipeline.py`` from the project root.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_final_evaluation import DEFAULT_CONFIG, load_config

STAGES = (
    "check",
    "data",
    "train-sl",
    "train-rl",
    "train-hybrid",
    "final",
    "verify",
)
TRAINING_STAGES = ("train-sl", "train-rl", "train-hybrid")
CHECKPOINT_NAME = "checkpoint.pt"
RL_SOURCE_DIR = Path("models/rl/dqn/medium_seed1042")
DQN_SEED = 1042
SL_MODEL = "xgboost"
SL_FEATURE_SET = "F4"
FINAL_OUTPUT_FILES = (
    "final_summary.csv",
    "final_by_scenario.csv",
    "final_paired.csv",
    "final_cells.csv",
    "final_tables.md",
    "final_evaluation_metadata.json",
)


@dataclass(frozen=True)
class ArtifactPaths:
    """Resolved paths used by the pipeline and the final evaluation contract."""

    predictor: Path
    rl_source: Path
    rl_final: Path
    hybrid: Path
    final_output: Path

    @classmethod
    def from_config(cls, root: Path, config: dict) -> "ArtifactPaths":
        controllers = config["controllers"]
        return cls(
            predictor=resolve_path(root, config["supervised"]["predictor"]),
            rl_source=resolve_path(root, RL_SOURCE_DIR),
            rl_final=resolve_path(root, controllers["rl_only"]["checkpoint"]),
            hybrid=resolve_path(root, controllers["hybrid"]["checkpoint"]),
            final_output=resolve_path(root, config["aggregate"]["output_dir"]),
        )


@dataclass(frozen=True)
class Action:
    """One planned step inside a pipeline stage."""

    kind: str
    description: str
    command: tuple[str, ...] = ()
    source: Path | None = None
    target: Path | None = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=(*STAGES, "all"),
        default=None,
        help="run one stage or all stages (default: all)",
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGES,
        help="first stage of a contiguous range",
    )
    parser.add_argument(
        "--to-stage",
        choices=STAGES,
        help="last stage of a contiguous range",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="final evaluation configuration (default: configs/final.yaml)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rebuild existing data, retrain selected artifacts and rerun evaluations",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="require existing model artifacts and skip the three training stages",
    )
    parser.add_argument(
        "--skip-integration",
        action="store_true",
        help="run only the hermetic test suite in the verify stage",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the stage plan and commands without executing or writing anything",
    )
    return parser.parse_args(argv)


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def selected_stages(args: argparse.Namespace) -> list[str]:
    if args.stage is not None and (args.from_stage or args.to_stage):
        raise ValueError("Use --stage or --from-stage/--to-stage, not both.")
    if args.stage == "all":
        return list(STAGES)
    if args.stage is not None:
        return [args.stage]

    start_name = args.from_stage or STAGES[0]
    end_name = args.to_stage or STAGES[-1]
    start = STAGES.index(start_name)
    end = STAGES.index(end_name)
    if start > end:
        raise ValueError(
            f"--from-stage {start_name} comes after --to-stage {end_name}."
        )
    return list(STAGES[start : end + 1])


def module_command(module: str, *arguments: str) -> tuple[str, ...]:
    return (sys.executable, "-m", module, *arguments)


def has_checkpoint(directory: Path) -> bool:
    return (directory / CHECKPOINT_NAME).is_file()


def artifact_status(paths: ArtifactPaths) -> dict[str, bool]:
    return {
        "SL predictor": paths.predictor.is_file(),
        "DQN source checkpoint": has_checkpoint(paths.rl_source),
        "RL-only checkpoint": has_checkpoint(paths.rl_final),
        "Hybrid checkpoint": has_checkpoint(paths.hybrid),
    }


def validate_skip_training(
    args: argparse.Namespace, stages: Sequence[str], paths: ArtifactPaths
) -> None:
    if args.skip_training and args.overwrite:
        raise ValueError("--overwrite cannot be combined with --skip-training.")
    if not args.skip_training:
        return

    # Simulate the artifact state through the selected stages. Installing an
    # already-trained DQN checkpoint is allowed under --skip-training; running
    # any training command is not.
    predictor = paths.predictor.is_file()
    rl_final = has_checkpoint(paths.rl_final)
    hybrid = has_checkpoint(paths.hybrid)
    missing: list[str] = []

    for stage in stages:
        if stage == "train-sl":
            if not predictor:
                missing.append(f"SL predictor ({paths.predictor})")
        elif stage == "train-rl":
            if not rl_final and has_checkpoint(paths.rl_source):
                rl_final = True
            elif not rl_final:
                missing.append(f"RL-only checkpoint ({paths.rl_final / CHECKPOINT_NAME})")
        elif stage == "train-hybrid":
            if not hybrid:
                missing.append(f"Hybrid checkpoint ({paths.hybrid / CHECKPOINT_NAME})")
        elif stage == "final":
            if not predictor:
                missing.append(f"SL predictor ({paths.predictor})")
            if not rl_final:
                missing.append(f"RL-only checkpoint ({paths.rl_final / CHECKPOINT_NAME})")
            if not hybrid:
                missing.append(f"Hybrid checkpoint ({paths.hybrid / CHECKPOINT_NAME})")

    if missing:
        raise RuntimeError(
            "--skip-training requires existing artifacts, but these are missing:\n  - "
            + "\n  - ".join(dict.fromkeys(missing))
        )


def _skip(description: str) -> Action:
    return Action("skip", description)


def plan_stage(
    stage: str,
    args: argparse.Namespace,
    root: Path,
    paths: ArtifactPaths,
) -> list[Action]:
    """Return the ordered actions for one stage without executing them."""
    if stage == "check":
        return [Action("check", "Check Python, packages, SUMO, network and artifacts")]

    if stage == "data":
        arguments = ["--skip-tests"]
        if args.overwrite:
            arguments.append("--overwrite")
        return [
            Action(
                "command",
                "Prepare routes, SUMO runs, baseline, dataset and EDA",
                module_command("experiments.prepare_data", *arguments),
            )
        ]

    if stage == "train-sl":
        if paths.predictor.is_file() and not args.overwrite:
            return [_skip(f"SL predictor already exists: {paths.predictor}")]
        if args.skip_training:
            raise RuntimeError(f"--skip-training requires an existing SL predictor: {paths.predictor}")
        return [
            Action(
                "command",
                f"Train {SL_MODEL}/{SL_FEATURE_SET} and save the selected predictor",
                module_command(
                    "src.supervised.train",
                    "--models",
                    SL_MODEL,
                    "--feature-set",
                    SL_FEATURE_SET,
                    "--tune",
                ),
            )
        ]

    if stage == "train-rl":
        target = paths.rl_final
        if has_checkpoint(target) and (args.skip_training or not args.overwrite):
            return [_skip(f"RL-only checkpoint already installed: {target}")]
        if args.skip_training:
            if not has_checkpoint(paths.rl_source):
                raise RuntimeError(
                    f"--skip-training requires an installed RL-only checkpoint: {target}"
                )
            return [
                Action(
                    "install",
                    "Install the selected DQN checkpoint at the final-config path",
                    source=paths.rl_source,
                    target=target,
                )
            ]

        actions: list[Action] = []
        if args.overwrite or not has_checkpoint(paths.rl_source):
            actions.append(
                Action(
                    "command",
                    f"Train DQN S0 seed {DQN_SEED}",
                    module_command(
                        "src.reinforcement.train",
                        "--agent",
                        "dqn",
                        "--scenario",
                        "medium",
                        "--seed",
                        str(DQN_SEED),
                        "--episodes",
                        "200",
                        "--duration",
                        "3600",
                        "--state",
                        "S0",
                    ),
                )
            )
        actions.append(
            Action(
                "install",
                "Install the selected DQN checkpoint at the final-config path",
                source=paths.rl_source,
                target=target,
            )
        )
        return actions

    if stage == "train-hybrid":
        target = paths.hybrid
        if has_checkpoint(target) and (args.skip_training or not args.overwrite):
            return [_skip(f"Hybrid checkpoint already exists: {target}")]
        if args.skip_training:
            raise RuntimeError(
                f"--skip-training requires an existing hybrid checkpoint: {target}"
            )
        return [
            Action(
                "require_predictor",
                "Require the selected SL predictor before hybrid training",
            ),
            Action(
                "command",
                f"Train hybrid S0P seed {DQN_SEED}",
                module_command(
                    "src.reinforcement.train",
                    "--agent",
                    "hybrid_dqn_s0_predictions",
                    "--scenario",
                    "medium",
                    "--seed",
                    str(DQN_SEED),
                    "--episodes",
                    "200",
                    "--duration",
                    "3600",
                    "--state",
                    "S0P",
                    "--output-dir",
                    "results/rl/hybrid",
                    "--save-dir",
                    "models/rl/hybrid",
                ),
            ),
        ]

    if stage == "final":
        arguments = [
            "--config",
            str(resolve_path(root, args.config)),
            "--stage",
            "all",
            "--skip-tests",
        ]
        if args.overwrite:
            arguments.append("--overwrite")
        return [
            Action(
                "require_final",
                "Require the predictor and controller checkpoints",
            ),
            Action(
                "command",
                "Run the final held-out evaluation and aggregate the report tables",
                module_command("experiments.run_final_evaluation", *arguments),
            ),
        ]

    if stage == "verify":
        actions = [
            Action(
                "command",
                "Run the default test suite",
                module_command("pytest", "-q"),
            )
        ]
        if not args.skip_integration:
            actions.append(
                Action(
                    "command",
                    "Run the integration test suite",
                    module_command("pytest", "-q", "-m", "integration"),
                )
            )
        actions.append(
            Action(
                "check_outputs",
                "Check the final tables and metadata exist and are non-empty",
            )
        )
        return actions

    raise ValueError(f"Unknown stage: {stage}")


def require_final_artifacts(paths: ArtifactPaths) -> None:
    missing = []
    if not paths.predictor.is_file():
        missing.append(f"SL predictor: {paths.predictor}")
    if not has_checkpoint(paths.rl_final):
        missing.append(f"RL-only checkpoint: {paths.rl_final / CHECKPOINT_NAME}")
    if not has_checkpoint(paths.hybrid):
        missing.append(f"Hybrid checkpoint: {paths.hybrid / CHECKPOINT_NAME}")
    if missing:
        raise FileNotFoundError(
            "Final evaluation requires these missing artifacts:\n  - "
            + "\n  - ".join(missing)
        )


def require_predictor(paths: ArtifactPaths) -> None:
    if not paths.predictor.is_file():
        raise FileNotFoundError(
            f"Hybrid training requires the selected SL predictor: {paths.predictor}. "
            "Run the train-sl stage first."
        )


def check_outputs(paths: ArtifactPaths) -> None:
    missing = [
        name
        for name in FINAL_OUTPUT_FILES
        if not (paths.final_output / name).is_file()
        or (paths.final_output / name).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(
            "Final outputs are missing or empty in "
            f"{paths.final_output}:\n  - " + "\n  - ".join(missing)
        )
    print(f"[ok] final outputs in {paths.final_output}")


def check_environment(root: Path, config_path: Path, config: dict, paths: ArtifactPaths) -> None:
    # Reuse the data-preparation checks so there is one definition of a valid
    # Python/SUMO environment.
    from experiments.prepare_data import check_packages, check_python, check_sumo

    check_python()
    check_packages()
    check_sumo(required=True)
    print(f"[ok] config {display_path(root, config_path)}")
    if not config["scenarios"]:
        raise ValueError("final.scenarios must not be empty")
    if not config["seeds"]:
        raise ValueError("final.seeds must not be empty")
    if len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("final.seeds contains duplicates")
    for label, exists in artifact_status(paths).items():
        detail = "present" if exists else "missing (training will create it)"
        print(f"[info] {label}: {detail}")


def display_path(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def install_checkpoint(source: Path, target: Path) -> None:
    source_checkpoint = source / CHECKPOINT_NAME
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"Source checkpoint is missing: {source_checkpoint}")
    if source.resolve() == target.resolve():
        raise ValueError("Source and target checkpoint directories must differ.")
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    if not has_checkpoint(target):
        raise FileNotFoundError(f"Installed checkpoint is missing: {target / CHECKPOINT_NAME}")
    print(f"[ok] installed {source} -> {target}")


def run_command(
    command: Sequence[str],
    cwd: Path,
    log: TextIO,
) -> None:
    """Run a child process, streaming its combined output to the console and log."""
    printable = subprocess.list2cmdline(list(command))
    print(f"\n$ {printable}")
    log.write(f"\n$ {printable}\n")
    log.flush()

    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        log.write(line)
        log.flush()
    returncode = process.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, list(command))


def execute_action(
    action: Action,
    root: Path,
    paths: ArtifactPaths,
    log: TextIO,
    runner: Callable[[Sequence[str], Path, TextIO], None],
) -> None:
    print(f"\n[{action.kind}] {action.description}")
    log.write(f"\n[{action.kind}] {action.description}\n")
    log.flush()

    if action.kind == "skip":
        return
    if action.kind == "command":
        runner(action.command, root, log)
        return
    if action.kind == "install":
        if action.source is None or action.target is None:
            raise ValueError("Install action requires a source and a target.")
        install_checkpoint(action.source, action.target)
        return
    if action.kind == "check":
        raise ValueError("Check actions are handled by the stage runner.")
    if action.kind == "require_predictor":
        require_predictor(paths)
        print(f"[ok] SL predictor {paths.predictor}")
        return
    if action.kind == "require_final":
        require_final_artifacts(paths)
        print("[ok] final evaluation artifacts are present")
        return
    if action.kind == "check_outputs":
        check_outputs(paths)
        return
    raise ValueError(f"Unknown action kind: {action.kind}")


def git_head(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def pipeline_run_dir(root: Path, started: datetime) -> Path:
    base = root / "results" / "pipeline"
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    candidate = base / stamp
    suffix = 1
    while candidate.exists():
        candidate = base / f"{stamp}-{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def write_manifest(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def print_dry_run(
    root: Path,
    config_path: Path,
    stages: Sequence[str],
    paths: ArtifactPaths,
    args: argparse.Namespace,
) -> None:
    print("Pipeline dry run (nothing will be executed or written)")
    print(f"Root: {root}")
    print(f"Config: {config_path}")
    print(f"Stages: {' -> '.join(stages)}")
    print("Artifacts:")
    for label, exists in artifact_status(paths).items():
        print(f"  [{'ok' if exists else 'missing'}] {label}")
    for stage in stages:
        print(f"\n[{stage}]")
        for action in plan_stage(stage, args, root, paths):
            if action.kind == "install":
                print(f"  install {action.source} -> {action.target}")
            elif action.command:
                print(f"  $ {subprocess.list2cmdline(list(action.command))}")
            else:
                print(f"  {action.kind}: {action.description}")


def run_pipeline(
    args: argparse.Namespace,
    root: Path = PROJECT_ROOT,
    runner: Callable[[Sequence[str], Path, TextIO], None] = run_command,
) -> int:
    root = Path(root).resolve()
    config_path = resolve_path(root, args.config)
    config = load_config(config_path)
    paths = ArtifactPaths.from_config(root, config)
    stages = selected_stages(args)
    validate_skip_training(args, stages, paths)

    if args.dry_run:
        print_dry_run(root, config_path, stages, paths, args)
        return 0

    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    run_dir = pipeline_run_dir(root, started)
    log_path = run_dir / "pipeline.log"
    manifest_path = run_dir / "manifest.json"
    manifest: dict = {
        "created_utc": started.isoformat(),
        "started_utc": started.isoformat(),
        "finished_utc": None,
        "git_head": git_head(root),
        "config": str(config_path),
        "options": {
            "stage": args.stage,
            "from_stage": args.from_stage,
            "to_stage": args.to_stage,
            "overwrite": args.overwrite,
            "skip_training": args.skip_training,
            "skip_integration": args.skip_integration,
        },
        "stages": stages,
        "status": "running",
        "log": display_path(root, log_path),
        "stage_records": [],
    }
    write_manifest(manifest_path, manifest)
    print(f"Pipeline log: {display_path(root, log_path)}")
    print(f"Pipeline stages: {' -> '.join(stages)}")

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"Pipeline started: {started.isoformat()}\n")
        log.write(f"Git HEAD: {manifest['git_head']}\n")
        log.write(f"Stages: {', '.join(stages)}\n")
        log.flush()
        try:
            for stage in stages:
                print(f"\n=== {stage} ===")
                log.write(f"\n=== {stage} ===\n")
                log.flush()
                stage_started = time.perf_counter()
                record: dict = {"stage": stage, "status": "running", "actions": []}
                manifest["stage_records"].append(record)
                actions = plan_stage(stage, args, root, paths)
                try:
                    for action in actions:
                        action_record = {
                            "kind": action.kind,
                            "description": action.description,
                            "status": "ok",
                        }
                        if action.command:
                            action_record["command"] = list(action.command)
                        if action.source is not None:
                            action_record["source"] = str(action.source)
                        if action.target is not None:
                            action_record["target"] = str(action.target)
                        record["actions"].append(action_record)
                        if action.kind == "check":
                            check_environment(root, config_path, config, paths)
                        else:
                            execute_action(action, root, paths, log, runner)
                        if action.kind == "skip":
                            action_record["status"] = "skipped"
                except Exception as exc:
                    record["status"] = "failed"
                    record["error"] = str(exc)
                    record["duration_s"] = round(time.perf_counter() - stage_started, 3)
                    manifest["status"] = "failed"
                    manifest["error"] = f"{stage}: {exc}"
                    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
                    write_manifest(manifest_path, manifest)
                    raise
                record["status"] = "ok"
                record["duration_s"] = round(time.perf_counter() - stage_started, 3)
                write_manifest(manifest_path, manifest)
        finally:
            log.write(f"\nPipeline finished: {datetime.now(timezone.utc).isoformat()}\n")
            log.flush()

    manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["duration_s"] = round(time.perf_counter() - clock, 3)
    write_manifest(manifest_path, manifest)
    print(f"\nPipeline complete in {manifest['duration_s']:.1f}s.")
    print(f"Log: {display_path(root, log_path)}")
    print(f"Manifest: {display_path(root, manifest_path)}")
    return 0


def main(
    argv: list[str] | None = None,
    root: Path = PROJECT_ROOT,
    runner: Callable[[Sequence[str], Path, TextIO], None] = run_command,
) -> int:
    args = parse_args(argv)
    try:
        return run_pipeline(args, root=root, runner=runner)
    except (
        RuntimeError,
        FileNotFoundError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"\n[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
