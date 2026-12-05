"""Deterministic seeding helpers.

Every training or evaluation entry point calls :func:`set_global_seed` once
before building models or environments so that runs are repeatable across
the SL and RL workflows.
"""

from __future__ import annotations

import json
import random
from typing import Any, Mapping

import numpy as np


def set_global_seed(seed: int) -> int:
    """Seed Python, NumPy and (when installed) torch RNGs.

    Returns the seed so callers can record it in metrics artefacts. torch is
    optional: SL models and Q-Learning must work without it.
    """
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    # PYTHONHASHSEED must be set before the interpreter starts (shell/CI
    # environment); assigning it here would only affect child processes.
    try:
        import torch
    except ImportError:
        return seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - CPU-only environments
        torch.cuda.manual_seed_all(seed)
    return seed


def capture_rng_state() -> dict[str, Any]:
    """Return a JSON-serialisable snapshot of the global RNGs.

    Python's ``random`` and NumPy's legacy global generator are always
    captured. torch is captured when it is installed, because the DQN uses it
    for network initialisation. Callers that also keep a local
    ``numpy.random.Generator`` (the agents do) must save its
    ``bit_generator.state`` separately.
    """
    python_state = random.getstate()
    numpy_name, numpy_keys, numpy_pos, numpy_has_gauss, numpy_cached = (
        np.random.get_state()
    )
    state: dict[str, Any] = {
        "python": {
            "version": int(python_state[0]),
            "internal": [int(value) for value in python_state[1]],
            "gauss_next": python_state[2],
        },
        "numpy_global": {
            "name": str(numpy_name),
            "keys": np.asarray(numpy_keys, dtype=np.uint32).tolist(),
            "pos": int(numpy_pos),
            "has_gauss": int(numpy_has_gauss),
            "cached_gaussian": float(numpy_cached),
        },
    }
    try:
        import torch
    except ImportError:
        return state
    state["torch"] = torch.get_rng_state().tolist()
    return state


def restore_rng_state(state: Mapping[str, Any] | None) -> bool:
    """Restore global RNGs from :func:`capture_rng_state` output.

    Returns ``False`` when ``state`` is missing (old checkpoints without RNG
    fields), so callers can keep their seed-initialised defaults.
    """
    if not state:
        return False
    python_state = state.get("python")
    if python_state:
        random.setstate(
            (
                int(python_state["version"]),
                tuple(int(value) for value in python_state["internal"]),
                python_state["gauss_next"],
            )
        )
    numpy_state = state.get("numpy_global")
    if numpy_state:
        np.random.set_state(
            (
                str(numpy_state["name"]),
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["pos"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )
    torch_state = state.get("torch")
    if torch_state is not None:
        import torch

        torch.set_rng_state(torch.tensor(torch_state, dtype=torch.uint8))
    return True


def encode_rng_state(state: Mapping[str, Any] | None) -> str | None:
    """Serialise a captured RNG snapshot for a NumPy ``.npz`` checkpoint."""
    return None if not state else json.dumps(dict(state), sort_keys=True)


def decode_rng_state(text: str | bytes | np.ndarray | None) -> dict[str, Any] | None:
    """Inverse of :func:`encode_rng_state`; ``None`` for legacy checkpoints."""
    if text is None:
        return None
    if isinstance(text, np.ndarray):
        if text.size == 0:
            return None
        text = str(text.item())
    decoded = json.loads(str(text))
    return decoded if isinstance(decoded, dict) else None
