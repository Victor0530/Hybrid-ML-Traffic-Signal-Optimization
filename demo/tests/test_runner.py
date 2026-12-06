from __future__ import annotations

import pytest

from demo.config import CONTROLLERS
from demo.runner import DemoRunner, _spec, available_controllers


def test_reserved_held_out_seeds_are_rejected():
    with pytest.raises(ValueError, match="reserved held-out"):
        DemoRunner("fixed", seed=6000)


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


def test_unknown_controller_is_rejected():
    with pytest.raises(ValueError, match="Unknown controller"):
        _spec("mystery")
