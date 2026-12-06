"""Record compact replays for the demo's no-SUMO fallback.

The recordings are gzipped JSON so the app can play a controller episode in a
cloud container without SUMO, checkpoints or a model download.

Usage:
    python -m demo.record_replays
    python -m demo.record_replays --controllers hybrid fixed --seeds 9001 --durations 300
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from demo.config import CONTROLLER_ORDER, DEMO_SEEDS, DURATIONS, REPLAY_DIR
from demo.runner import DemoRunner


def record(
    controller: str,
    scenario: str,
    seed: int,
    duration: int,
    overwrite: bool = False,
) -> Path:
    target = REPLAY_DIR / f"{controller}_{scenario}_{seed}_{duration}.json.gz"
    if target.is_file() and not overwrite:
        print(f"skip {target.name} (exists)")
        return target
    frames: list[dict[str, Any]] = []
    runner = DemoRunner(controller, scenario=scenario, seed=seed, duration=duration)
    started = time.monotonic()
    summary = runner.run(lambda frame: frames.append(frame))
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "controller": controller,
        "label": runner.label,
        "scenario": scenario,
        "seed": seed,
        "duration": duration,
        "source": "replay",
        "frames": frames,
        "summary": summary,
    }
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
    elapsed = time.monotonic() - started
    print(f"wrote {target.name} ({target.stat().st_size / 1024:.0f} KiB, {elapsed:.1f}s)")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=CONTROLLER_ORDER,
        default=list(CONTROLLER_ORDER),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEMO_SEEDS))
    parser.add_argument("--durations", nargs="+", type=int, choices=DURATIONS, default=[300])
    parser.add_argument("--scenario", default="medium")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    for seed in args.seeds:
        if seed not in DEMO_SEEDS:
            raise SystemExit(f"Replay seed {seed} is not a demo seed: {DEMO_SEEDS}")
    for duration in args.durations:
        for seed in args.seeds:
            for controller in args.controllers:
                record(
                    controller,
                    args.scenario,
                    seed,
                    duration,
                    overwrite=args.overwrite,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
