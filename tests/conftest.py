"""Shared prerequisites for integration tests.

The default test run is hermetic and deselects ``integration`` tests. The
fixtures below make an explicitly requested integration run degrade to a skip
when generated data or the local SUMO/TraCI installation is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SL_DATASET = PROJECT_ROOT / "data" / "processed" / "sl_dataset.csv"
GENERATED_LOW_ROUTE = (
    PROJECT_ROOT / "sumo" / "routes" / "generated" / "low_seed42.rou.xml"
)
INTERSECTION_NETWORK = PROJECT_ROOT / "sumo" / "network" / "intersection.net.xml"


@pytest.fixture(scope="session")
def processed_dataset() -> Path:
    """Require the generated SL dataset (see ``build_dataset``)."""
    if not SL_DATASET.is_file():
        pytest.skip(
            f"{SL_DATASET} is missing; run "
            "`python -m src.preprocessing.build_dataset` first"
        )
    return SL_DATASET


@pytest.fixture(scope="session")
def generated_baseline_artifacts() -> tuple[Path, Path]:
    """Require the canonical generated route and the network used by tests."""
    missing = [
        path
        for path in (GENERATED_LOW_ROUTE, INTERSECTION_NETWORK)
        if not path.is_file()
    ]
    if missing:
        pytest.skip(
            "Generated baseline artifacts are missing: "
            + ", ".join(str(path) for path in missing)
            + "; run `python -m src.simulation.scenario_generator --all --seed 42`"
        )
    return GENERATED_LOW_ROUTE, INTERSECTION_NETWORK


@pytest.fixture(scope="session")
def sumo_available() -> str:
    """Require an importable TraCI client and a local ``sumo`` binary."""
    pytest.importorskip("traci")

    from src.simulation.sumo_binary import resolve_sumo_binary

    try:
        return resolve_sumo_binary("sumo")
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
