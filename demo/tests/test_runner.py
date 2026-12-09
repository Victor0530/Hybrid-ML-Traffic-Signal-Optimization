from __future__ import annotations

from pathlib import Path

import pytest

from demo.config import CONTROLLERS, DEMO_SEEDS, RESERVED_SEEDS
from demo.runner import DemoRunner, _spec, available_controllers


@pytest.mark.parametrize("seed", RESERVED_SEEDS)
def test_reserved_held_out_seeds_are_rejected(seed):
    with pytest.raises(ValueError, match="reserved held-out"):
        DemoRunner("fixed", seed=seed)


def test_demo_seed_pool_is_fresh_and_disjoint_from_reserved():
    assert DEMO_SEEDS == (9001, 9002, 9003, 9004)
    assert RESERVED_SEEDS == (6000, 6001, 6002, 6003, 7000, 7001, 7002, 7003)
    assert not set(DEMO_SEEDS) & set(RESERVED_SEEDS)


def test_only_fresh_demo_seeds_are_accepted():
    with pytest.raises(ValueError, match="Demo seeds"):
        DemoRunner("fixed", seed=1234)


def test_duration_is_limited_to_the_demo_choices():
    with pytest.raises(ValueError, match="duration"):
        DemoRunner("fixed", seed=9001, duration=299)


def test_all_four_controllers_are_available_with_curated_assets():
    available = set(available_controllers())
    assert available == {"fixed", "actuated", "rl_only", "hybrid"}
    assert CONTROLLERS["hybrid"].available()
    assert CONTROLLERS["rl_only"].available()
    assert CONTROLLERS["actuated"].available()


def test_final_hybrid_spec_points_at_the_s0p_checkpoint():
    hybrid = CONTROLLERS["hybrid"]
    assert hybrid.label == "S0P DQN hybrid"
    assert hybrid.subtitle == "S0 + four 300 s predictions"
    assert hybrid.one_line_label == "S0P DQN hybrid (S0 + predictions)"
    assert hybrid.agent == "hybrid_dqn_s0_predictions"
    assert hybrid.state == "S0P"
    assert hybrid.checkpoint_rel == Path("checkpoints") / "hybrid_s0_predictions"
    assert hybrid.checkpoint_path is not None
    assert hybrid.checkpoint_path.name == "hybrid_s0_predictions"
    assert (hybrid.checkpoint_path / "checkpoint.pt").stat().st_size == 347_957
    assert (hybrid.checkpoint_path / "predictor.joblib").stat().st_size == 321_841
    assert hybrid.predictor_path == hybrid.checkpoint_path / "predictor.joblib"
    assert CONTROLLERS["rl_only"].label == "S0 DQN RL-only"


def test_unknown_controller_is_rejected():
    with pytest.raises(ValueError, match="Unknown controller"):
        _spec("mystery")
