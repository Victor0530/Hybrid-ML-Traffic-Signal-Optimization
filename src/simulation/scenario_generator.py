"""Generate SUMO route files from the traffic scenario configuration.

Demand is defined per approach in vehicles per hour and split into straight,
left and right movements. Two arrival processes are supported:

* ``deterministic``: one ``<flow>`` per movement with ``vehsPerHour``. SUMO
  inserts vehicles at equal headways, so every run of a scenario sees the same
  arrival times. Select it explicitly when inspection flows are wanted.
* ``poisson``: one ``<vehicle>`` per sampled arrival, with exponential
  inter-arrival times drawn from the scenario seed. A seed is mandatory: a
  missing seed raises ``ValueError`` rather than quietly generating
  deterministic flows. A separate route file is written per
  ``(scenario, seed)``, so the four evaluation seeds are independent demand
  realisations (SIM-1).

The process is selected by ``simulation.arrival_process`` in
``configs/traffic_scenarios.yaml``. Poisson sampling is reproducible: the
generator uses ``numpy.random.default_rng([seed, scenario_index])``.

Usage:
    python -m src.simulation.scenario_generator --scenario medium --seed 42
    python -m src.simulation.scenario_generator --all --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "traffic_scenarios.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "sumo" / "routes" / "generated"

DIRECTIONS = ("north", "south", "east", "west")
MOVEMENTS = ("straight", "left", "right")
ARRIVAL_PROCESSES = ("deterministic", "poisson")

# For right-hand traffic: destination edge for each movement.
DESTINATIONS = {
    "north": {"straight": "south_out", "left": "east_out", "right": "west_out"},
    "south": {"straight": "north_out", "left": "west_out", "right": "east_out"},
    "east": {"straight": "west_out", "left": "south_out", "right": "north_out"},
    "west": {"straight": "east_out", "left": "north_out", "right": "south_out"},
}


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def arrival_process(config: dict) -> str:
    process = str(config["simulation"].get("arrival_process", "deterministic"))
    if process not in ARRIVAL_PROCESSES:
        raise ValueError(
            f"Unknown arrival_process {process!r}; choose from {ARRIVAL_PROCESSES}"
        )
    return process


def get_demand_phases(scenario: dict, duration: float) -> list[dict]:
    """Return demand phases with explicit begin/end/demand keys."""
    if "phases" in scenario:
        return scenario["phases"]
    return [{"begin": 0, "end": duration, "demand": scenario["demand"]}]


def _route_lines() -> list[str]:
    lines = []
    for direction in DIRECTIONS:
        for movement in MOVEMENTS:
            destination = DESTINATIONS[direction][movement]
            lines.append(
                f'    <route id="route_{direction}_{movement}" '
                f'edges="{direction}_in {destination}"/>'
            )
    return lines


def _poisson_vehicle_lines(
    scenario_name: str,
    config: dict,
    seed: int,
) -> list[str]:
    """Sample Poisson arrivals for every demand phase and movement.

    Each movement is an independent Poisson process with rate
    ``approach_rate * turning_split[movement]`` vehicles per hour. Because
    independent Poisson processes add, the total approach demand is also
    Poisson with the configured approach rate.
    """
    scenario = config["scenarios"][scenario_name]
    simulation = config["simulation"]
    duration = float(simulation["duration"])
    split = simulation["turning_split"]
    scenario_index = list(config["scenarios"]).index(scenario_name)
    rng = np.random.default_rng([int(seed), int(scenario_index)])

    lines: list[str] = []
    vehicles: list[tuple[float, int, str]] = []
    sequence = 0
    for phase_index, phase in enumerate(get_demand_phases(scenario, duration)):
        begin = float(phase["begin"])
        end = float(phase["end"])
        for direction in DIRECTIONS:
            approach_rate = float(phase["demand"][direction])
            for movement in MOVEMENTS:
                rate = approach_rate * float(split[movement])
                if rate <= 0:
                    continue
                mean_headway = 3600.0 / rate
                departure = begin
                index = 0
                while True:
                    departure += float(rng.exponential(mean_headway))
                    if departure >= end:
                        break
                    vehicles.append(
                        (
                            departure,
                            sequence,
                            f'    <vehicle id="veh_{scenario_name}_{phase_index}_'
                            f'{direction}_{movement}_{index}" '
                            f'route="route_{direction}_{movement}" '
                            f'depart="{departure:.2f}" '
                            f'departLane="best" departSpeed="max"/>',
                        )
                    )
                    sequence += 1
                    index += 1
    # SUMO loads route files incrementally and expects departures in time
    # order; an unsorted file silently truncates demand.
    vehicles.sort(key=lambda item: (item[0], item[1]))
    lines.extend(line for _, _, line in vehicles)
    return lines


def build_route_xml(
    scenario_name: str,
    config: dict,
    seed: int | None = None,
) -> str:
    """Return the route XML for one scenario.

    ``seed`` selects Poisson sampling. Under ``arrival_process: poisson`` a
    seed is required so the realisation is reproducible; omitting it is an
    error, not a fallback. Set ``arrival_process: deterministic`` explicitly
    to inspect the equal-headway ``vehsPerHour`` flows.
    """
    if scenario_name not in config["scenarios"]:
        raise KeyError(f"Unknown scenario: {scenario_name}")
    process = arrival_process(config)
    if process == "poisson" and seed is None:
        raise ValueError(
            "Poisson demand requires a seed: pass an integer seed so each "
            "demand realisation is reproducible. To generate equal-headway "
            "flows without a seed, set simulation.arrival_process to "
            "'deterministic' explicitly."
        )

    scenario = config["scenarios"][scenario_name]
    simulation = config["simulation"]
    duration = float(simulation["duration"])
    split = simulation["turning_split"]

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- Generated from configs/traffic_scenarios.yaml: {scenario_name}"
        + (f", arrival_process=poisson, seed={seed}" if process == "poisson" else "")
        + " -->",
        "<routes>",
        '    <vType id="car" vClass="passenger" accel="2.6" decel="4.5" sigma="0.5"',
        '           length="5.0" minGap="2.5" maxSpeed="13.89"/>',
        "",
    ]
    lines.extend(_route_lines())
    lines.append("")

    if process == "poisson":
        assert seed is not None
        lines.extend(_poisson_vehicle_lines(scenario_name, config, int(seed)))
        lines.append("")
    else:
        for phase_index, phase in enumerate(
            get_demand_phases(scenario, duration)
        ):
            begin, end = phase["begin"], phase["end"]
            lines.append(f"    <!-- Demand phase {phase_index}: {begin}-{end} s -->")
            for direction in DIRECTIONS:
                approach_rate = phase["demand"][direction]
                for movement in MOVEMENTS:
                    rate = approach_rate * split[movement]
                    if rate <= 0:
                        continue
                    lines.append(
                        f'    <flow id="flow_{scenario_name}_{direction}_'
                        f'{movement}_{phase_index}" '
                        f'route="route_{direction}_{movement}" '
                        f'begin="{begin}" end="{end}" '
                        f'vehsPerHour="{rate:.1f}" departLane="best" '
                        f'departSpeed="max"/>'
                    )
            lines.append("")

    lines.append("</routes>")
    return "\n".join(lines) + "\n"


def route_path_for(
    scenario_name: str,
    config: dict,
    seed: int | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    suffix: str = "",
) -> Path:
    """Return the route-file path for one scenario (and seed in Poisson mode).

    Poisson mode requires a seed for the same reason
    :func:`build_route_xml` does; there is no deterministic path fallback.
    """
    if arrival_process(config) == "poisson":
        if seed is None:
            raise ValueError(
                "Poisson demand requires a seed: pass an integer seed or set "
                "simulation.arrival_process to 'deterministic' explicitly."
            )
        name = f"{scenario_name}_seed{int(seed)}{suffix}.rou.xml"
    else:
        name = f"{scenario_name}{suffix}.rou.xml"
    return Path(output_dir) / name


def write_scenario_routes(
    scenario_name: str,
    config: dict | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    suffix: str = "",
    seed: int | None = None,
) -> Path:
    config = config or load_config()
    if scenario_name not in config["scenarios"]:
        raise KeyError(f"Unknown scenario: {scenario_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = route_path_for(
        scenario_name, config, seed=seed, output_dir=output_dir, suffix=suffix
    )
    output_path.write_text(
        build_route_xml(scenario_name, config, seed=seed), encoding="utf-8"
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scenario", choices=None, help="scenario name")
    group.add_argument("--all", action="store_true", help="generate every scenario")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    names = list(config["scenarios"]) if args.all else [args.scenario]
    if args.scenario and args.scenario not in config["scenarios"]:
        parser.error(
            f"unknown scenario {args.scenario!r}; "
            f"choose from {', '.join(config['scenarios'])}"
        )
    if arrival_process(config) == "poisson" and args.seed is None:
        parser.error("--seed is required when simulation.arrival_process is 'poisson'")

    for name in names:
        path = write_scenario_routes(
            name, config, args.output_dir, seed=args.seed
        )
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
