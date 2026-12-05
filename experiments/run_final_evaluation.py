"""Run the final held-out comparison and regenerate the report artifacts.

This is the single entry point for the final held-out evaluation. It deliberately
does not contain a second implementation of simulation, evaluation or
aggregation: every stage calls the same module used during development, skips
outputs that already exist, and stops on the first failure.

The reserved test seeds live in ``configs/final.yaml`` and are never used for
tuning. The supervised test split is evaluated exactly once; if its metrics
file already exists the stage is skipped, and ``--overwrite`` refuses to rerun
it rather than silently violating the test-once contract.

Typical use from the project root::

    python -m experiments.run_final_evaluation
    python -m experiments.run_final_evaluation --check-only
    python -m experiments.run_final_evaluation --stage aggregate
    python -m experiments.run_final_evaluation --stage final-fixed --overwrite
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Allow both ``python -m experiments.run_final_evaluation`` and
# ``python experiments/run_final_evaluation.py`` from the project root.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "final.yaml"
STAGES = ("sl-test", "final-fixed", "final-actuated", "final-rl", "final-hybrid", "aggregate", "tests")
NETWORK_CONFIG = PROJECT_ROOT / "sumo" / "network" / "intersection.sumocfg"
NETWORK_FILE = PROJECT_ROOT / "sumo" / "network" / "intersection.net.xml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--stage",
        choices=(*STAGES, "all"),
        default="all",
        help="run one stage or the complete final pipeline (default: all)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rerun controller evaluations whose output already exists",
    )
    parser.add_argument("--skip-tests", action="store_true", help="do not run pytest")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate config, checkpoints, SUMO and the network, then exit",
    )
    return parser.parse_args(argv)


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or "final" not in config:
        raise ValueError(f"{path} must contain a top-level 'final' mapping")
    return config["final"]


def eval_files(directory: Path) -> list[Path]:
    return sorted(Path(directory).rglob("eval_*.csv"))


def run_module(module: str, description: str, *arguments: str) -> None:
    print(f"\n=== {description} ===")
    subprocess.run(
        [sys.executable, "-m", module, *arguments],
        cwd=PROJECT_ROOT,
        check=True,
    )


def check_environment(config: dict[str, Any]) -> None:
    from src.simulation.sumo_binary import get_sumo_version, resolve_sumo_binary

    if sys.version_info < (3, 10):
        raise RuntimeError(
            f"Python 3.10+ is required; this interpreter is {sys.version.split()[0]}."
        )
    print(f"[ok] Python {sys.version.split()[0]}")

    try:
        binary = resolve_sumo_binary("sumo")
        version = get_sumo_version(binary)
    except Exception as exc:  # noqa: BLE001 - report the environment failure clearly
        raise RuntimeError(
            "SUMO could not be found. Install Eclipse SUMO, set SUMO_HOME, "
            "and make sure `sumo` is on PATH."
        ) from exc
    print(f"[ok] SUMO {version} ({binary})")

    for path in (NETWORK_CONFIG, NETWORK_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Missing SUMO network file: {path}")
    print(f"[ok] network {NETWORK_CONFIG.relative_to(PROJECT_ROOT)}")

    if not config["scenarios"]:
        raise ValueError("final.scenarios must not be empty")
    if not config["seeds"]:
        raise ValueError("final.seeds must not be empty")
    if len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("final.seeds contains duplicates")

    supervised = config["supervised"]
    predictor = project_path(supervised["predictor"])
    if not predictor.exists():
        raise FileNotFoundError(f"Missing SL predictor: {predictor}")
    print(f"[ok] SL predictor {predictor.relative_to(PROJECT_ROOT)}")

    for label, controller in config["controllers"].items():
        if "checkpoint" not in controller:
            continue
        checkpoint = project_path(controller["checkpoint"])
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing {label} checkpoint: {checkpoint}")
        print(f"[ok] {label} checkpoint {checkpoint.relative_to(PROJECT_ROOT)}")


def supervised_test_path(config: dict[str, Any]) -> Path:
    supervised = config["supervised"]
    output = project_path(supervised["output_dir"])
    return output / supervised["feature_set"] / f"{supervised['model']}_test.json"


def run_sl_test(config: dict[str, Any], overwrite: bool) -> None:
    supervised = config["supervised"]
    output = supervised_test_path(config)
    if output.exists():
        if overwrite:
            raise RuntimeError(
                f"Refusing to rerun the supervised test split: {output} already exists. "
                "The test split must be evaluated once; inspect the existing metrics instead."
            )
        print(f"[skip] supervised test already evaluated: {output.relative_to(PROJECT_ROOT)}")
        return

    run_module(
        "src.supervised.evaluate",
        "Final supervised test split (evaluated once)",
        "--model",
        supervised["model"],
        "--feature-set",
        supervised["feature_set"],
        "--split",
        "test",
        "--predictor",
        str(project_path(supervised["predictor"])),
        "--output-dir",
        str(project_path(supervised["output_dir"])),
        # The single permitted test-split evaluation; the one-shot guard above
        # stops a second run even with --overwrite.
        "--allow-test-split",
    )


def run_controller(label: str, config: dict[str, Any], overwrite: bool) -> None:
    controller = config["controllers"][label]
    output_dir = project_path(controller["output_dir"])
    existing = eval_files(output_dir)
    if existing and not overwrite:
        print(f"[skip] {label} already has {len(existing)} evaluation file(s) in {output_dir}")
        return
    if existing:
        for path in existing:
            path.unlink()
        print(f"[clean] removed {len(existing)} old {label} evaluation file(s)")

    arguments = [
        "--agent",
        controller["agent"],
        "--scenarios",
        *(str(scenario) for scenario in config["scenarios"]),
        "--seeds",
        *(str(seed) for seed in config["seeds"]),
        "--duration",
        str(config["duration"]),
        "--output-dir",
        str(output_dir),
    ]
    if "checkpoint" in controller:
        checkpoint_args = [
            "--checkpoint",
            str(project_path(controller["checkpoint"])),
        ]
        if "state" in controller:
            checkpoint_args.extend(["--state", controller["state"]])
        arguments.extend(checkpoint_args)
    run_module(
        "src.reinforcement.evaluate",
        f"Final {label} evaluation ({len(config['scenarios'])} scenarios x {len(config['seeds'])} seeds)",
        *arguments,
    )


def run_aggregate(config: dict[str, Any]) -> None:
    aggregate = config["aggregate"]
    arguments = ["--reference", config["reference"]]
    for label, controller in config["controllers"].items():
        directory = project_path(controller["output_dir"])
        if not eval_files(directory):
            raise FileNotFoundError(
                f"No evaluation files for {label} in {directory}; run its final stage first."
            )
        arguments.extend(["--run", f"{label}={directory}"])

    curves = project_path(aggregate["learning_curves"])
    if curves.exists():
        arguments.extend(["--learning-curves", str(curves)])
    else:
        print(f"[warn] learning curves not found; skipping curve figure: {curves}")
    arguments.extend(["--output-dir", str(project_path(aggregate["output_dir"]))])
    run_module("src.evaluation.aggregate_results", "Final tables and figures", *arguments)


def write_metadata(config: dict[str, Any], stages: list[str], started: datetime) -> Path:
    output = project_path(config["aggregate"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=False,
    ).stdout.strip()
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "started_utc": started.isoformat(),
        "git_head": git_head,
        "stages": stages,
        "scenarios": list(config["scenarios"]),
        "seeds": list(config["seeds"]),
        "duration": config["duration"],
        "reference": config["reference"],
        "controllers": config["controllers"],
        "supervised": config["supervised"],
    }
    path = output / "final_evaluation_metadata.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    config_path = project_path(args.config)
    config = load_config(config_path)
    print(f"[ok] config {config_path.relative_to(PROJECT_ROOT)}")
    check_environment(config)
    if args.check_only:
        print("\nEnvironment check passed.")
        return 0

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if args.skip_tests and "tests" in stages:
        stages.remove("tests")

    for stage in stages:
        if stage == "sl-test":
            run_sl_test(config, args.overwrite)
        elif stage == "final-fixed":
            run_controller("fixed", config, args.overwrite)
        elif stage == "final-actuated":
            run_controller("actuated", config, args.overwrite)
        elif stage == "final-rl":
            run_controller("rl_only", config, args.overwrite)
        elif stage == "final-hybrid":
            run_controller("hybrid", config, args.overwrite)
        elif stage == "aggregate":
            run_aggregate(config)
        elif stage == "tests":
            run_module("pytest", "Test suite", "-q")
        else:
            raise ValueError(f"Unknown stage: {stage}")

    metadata = write_metadata(config, stages, started)
    elapsed = time.perf_counter() - clock
    print(f"\nDone in {elapsed:.1f}s.")
    print(f"Metadata: {metadata.relative_to(PROJECT_ROOT)}")
    print(f"Report inputs: {project_path(config['aggregate']['output_dir']).relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"\n[error] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
