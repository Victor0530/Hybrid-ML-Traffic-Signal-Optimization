"""Tests for scenario route generation (deterministic and Poisson)."""

from __future__ import annotations

import copy

import pytest

from src.simulation.scenario_generator import (
    DIRECTIONS,
    MOVEMENTS,
    build_route_xml,
    get_demand_phases,
    load_config,
    route_path_for,
    write_scenario_routes,
)


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def deterministic_config(config: dict) -> dict:
    """The shipped config with the arrival process selected explicitly."""
    data = copy.deepcopy(config)
    data["simulation"]["arrival_process"] = "deterministic"
    return data


def test_all_scenarios_have_demand(config: dict) -> None:
    assert set(config["scenarios"]) == {
        "low",
        "medium",
        "high",
        "uneven",
        "changing",
    }
    for name, scenario in config["scenarios"].items():
        assert "demand" in scenario or "phases" in scenario, name


def test_medium_has_twelve_routes_and_flows(deterministic_config: dict) -> None:
    xml = build_route_xml("medium", deterministic_config)

    assert xml.count('<route id="route_') == len(DIRECTIONS) * len(MOVEMENTS)
    assert xml.count("<flow ") == len(DIRECTIONS) * len(MOVEMENTS)
    # 600 veh/h per approach x 0.70 straight = 420 veh/h
    assert 'vehsPerHour="420.0"' in xml
    assert 'vehsPerHour="90.0"' in xml


def test_changing_scenario_has_three_demand_phases(deterministic_config: dict) -> None:
    phases = get_demand_phases(
        deterministic_config["scenarios"]["changing"],
        deterministic_config["simulation"]["duration"],
    )

    assert len(phases) == 3
    assert [(phase["begin"], phase["end"]) for phase in phases] == [
        (0, 1800),
        (1800, 2700),
        (2700, 3600),
    ]
    xml = build_route_xml("changing", deterministic_config)
    assert xml.count("<flow ") == 3 * len(DIRECTIONS) * len(MOVEMENTS)


def test_high_scenario_is_calibrated_at_700(config: dict) -> None:
    demand = config["scenarios"]["high"]["demand"]
    assert all(rate == 700 for rate in demand.values())


def test_written_route_files_are_byte_identical(
    deterministic_config: dict, tmp_path
) -> None:
    first = write_scenario_routes(
        "changing", deterministic_config, tmp_path / "first"
    )
    second = write_scenario_routes(
        "changing", deterministic_config, tmp_path / "second"
    )

    assert first.read_bytes() == second.read_bytes()


def test_poisson_without_seed_raises(config: dict, tmp_path) -> None:
    with pytest.raises(ValueError, match="requires a seed"):
        build_route_xml("medium", config)
    with pytest.raises(ValueError, match="requires a seed"):
        route_path_for("medium", config)
    with pytest.raises(ValueError, match="requires a seed"):
        write_scenario_routes("medium", config, tmp_path)


def test_poisson_route_is_seeded_and_reproducible(config: dict) -> None:
    first = build_route_xml("medium", config, seed=42)
    repeat = build_route_xml("medium", config, seed=42)
    other = build_route_xml("medium", config, seed=43)

    assert first == repeat
    assert first != other
    assert "<flow " not in first
    assert first.count("<vehicle ") > 0


def test_poisson_volume_matches_configured_rate(config: dict) -> None:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(build_route_xml("medium", config, seed=42))
    departures = [float(vehicle.get("depart")) for vehicle in root.findall("vehicle")]

    # 600 veh/h/approach x 4 approaches x 1 h = 2,400 expected arrivals.
    assert 2_100 <= len(departures) <= 2_700
    assert min(departures) >= 0
    assert max(departures) < config["simulation"]["duration"]


def test_poisson_changing_scenario_samples_each_phase(config: dict) -> None:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(build_route_xml("changing", config, seed=42))
    departures = [float(vehicle.get("depart")) for vehicle in root.findall("vehicle")]

    # 400 veh/h/approach for 1,800 s + 800 for 900 s + 400 for 900 s = 2,000.
    assert 1_750 <= len(departures) <= 2_250
    assert all(0 <= departure < config["simulation"]["duration"] for departure in departures)


def test_poisson_route_paths_include_seed(config: dict, tmp_path) -> None:
    first = write_scenario_routes("medium", config, tmp_path, seed=42)
    other = write_scenario_routes("medium", config, tmp_path, seed=43)

    assert first.name == "medium_seed42.rou.xml"
    assert other.name == "medium_seed43.rou.xml"
    assert first.read_bytes() != other.read_bytes()
