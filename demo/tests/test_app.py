"""AppTest coverage for the demo shell and the demo/reference views.

These tests never launch SUMO: the live worker is replaced with an inline fake
runner, and replay pacing sleeps are patched out.
"""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from demo.config import (
    CONTROLLER_ORDER,
    PROJECT_ROOT,
    RESERVED_SEEDS,
    SIGNAL_HEIGHT,
    VIEWS,
)


def _app(view: str) -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "demo" / "app.py"), default_timeout=60)
    app.session_state["demo_view"] = view
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app


def _markdown_text(app: AppTest) -> str:
    return "\n".join(item.value for item in app.markdown)


def _caption_text(app: AppTest) -> str:
    return "\n".join(item.value for item in app.caption)


# ---- Shell: signal, navigation, fallback ------------------------------------


def test_signal_has_one_height_on_every_view(monkeypatch):
    import demo.components.signal_nav as signal_module

    calls: list[dict[str, Any]] = []

    def fake_signal(**kwargs):
        calls.append(kwargs)
        return None

    monkeypatch.setattr(signal_module, "signal_nav", fake_signal)
    for view in VIEWS:
        _app(view)
    assert len(calls) == len(VIEWS)
    assert 560 <= SIGNAL_HEIGHT <= 600
    for call in calls:
        assert call["height"] == SIGNAL_HEIGHT
        assert call["compact"] is False
        assert call["key"] == "signal_nav"  # one persistent component


def test_no_native_navigation_pill_when_component_available():
    for view in ("overview", "live", "forecast"):
        app = _app(view)
        assert len(app.segmented_control) == 0, view
        assert not any(button.key.startswith("fallback_nav_") for button in app.button)
    # Results keeps a metric segmented control, but never a view navigation one.
    app = _app("results")
    for control in app.segmented_control:
        assert set(control.options) <= {"Travel time", "Queue", "Waiting", "Throughput"}


def test_fallback_navigation_appears_only_when_component_missing(monkeypatch):
    import demo.components.signal_nav as signal_module

    monkeypatch.setattr(signal_module, "SIGNAL_NAV_AVAILABLE", False)
    app = _app("overview")
    fallback = [button for button in app.button if button.key.startswith("fallback_nav_")]
    assert len(fallback) == 4
    live_button = next(button for button in fallback if button.key == "fallback_nav_live")
    live_button.click().run()
    assert not app.exception
    assert app.session_state["demo_view"] == "live"


def test_stale_signal_value_does_not_override_navigation(monkeypatch):
    import demo.components.signal_nav as signal_module

    # The component keeps returning the last clicked view; after a button-driven
    # navigation the stale value must be consumed, not replayed.
    monkeypatch.setattr(signal_module, "signal_nav", lambda **kwargs: "live")
    app = _app("overview")
    assert app.session_state["demo_view"] == "live"
    # Simulate a CTA-style navigation back to overview on the next run.
    app.session_state["demo_view"] = "overview"
    app.run()
    assert not app.exception
    assert app.session_state["demo_view"] == "overview"


# ---- Overview ----------------------------------------------------------------


def test_overview_renders_three_equal_cards_with_ctas():
    app = _app("overview")
    labels = [
        button.label
        for button in app.button
        if not button.key.startswith("secondary_nav_")
    ]
    assert len(labels) == 3
    assert any("live" in label.lower() for label in labels)
    text = _markdown_text(app)
    for title in ("Watch a controller", "Inspect the SL input", "Read the evidence"):
        assert title in text
    assert "numerically ahead of RL-only" in text
    assert "7000–7003" in text
    assert "DQN S0 / S0P hybrid" in text


# ---- Live run ----------------------------------------------------------------


def test_live_view_one_row_of_four_selectors_and_large_actions():
    app = _app("live")
    labels = [item.label for item in app.selectbox]
    assert labels == ["Controller", "Scenario", "Demo seed", "Duration"]
    button_labels = [button.label for button in app.button]
    for expected in ("Run live", "Replay selected", "Replay last", "Clear session"):
        assert expected in button_labels
    text = _markdown_text(app)
    assert "7000–7003" in text
    assert "S0P DQN hybrid" in text


def test_replay_selected_availability_and_disabled_reason():
    app = _app("live")
    replay = app.button(key="replay_selected")
    assert not replay.disabled  # default hybrid/medium/9001/300 is recorded
    assert "Replay selected plays the recording" in _caption_text(app)

    app.selectbox(key="live_duration").set_value(600).run()
    app.selectbox(key="live_seed").set_value(9002).run()
    assert not app.exception
    replay = app.button(key="replay_selected")
    assert replay.disabled
    captions = _caption_text(app)
    assert "No recording for" in captions
    assert "9001–9004" in captions  # coverage is explained, not just "disabled"


def test_replay_last_disabled_until_something_finished():
    app = _app("live")
    assert app.button(key="replay_last").disabled


class _FakeRunner:
    """Inline stand-in for DemoRunner; emits three frames and a summary."""

    def __init__(self, controller: str, scenario: str, seed: int, duration: int) -> None:
        self.controller = controller
        self.scenario = scenario
        self.seed = seed
        self.duration = duration

    def run(self, on_frame) -> dict[str, Any]:
        for t in (1.0, 2.0, 3.0):
            on_frame(
                {
                    "t": t,
                    "phase": 0,
                    "queues": [1, 0, 0, 0],
                    "waiting": [2, 0, 0, 0],
                    "arrived_total": 2,
                    "vehicles": [
                        {"id": "v1", "x": 1.23456, "y": 2.34567, "edge": "north_in", "speed": 3.0}
                    ],
                }
            )
        return {
            "controller": self.controller,
            "label": self.controller,
            "scenario": self.scenario,
            "seed": self.seed,
            "duration": self.duration,
            "mean_travel_time_s": 101.5,
            "mean_queue_total": 9.25,
            "mean_waiting_total": 150.0,
            "throughput_veh_per_h": 1500.0,
            "source": "live",
        }


@pytest.fixture()
def inline_worker(monkeypatch):
    import demo.views.live as live_module

    monkeypatch.setattr(live_module, "_spawn_worker", lambda target: target())
    monkeypatch.setattr(live_module, "_pace", lambda _seconds: None)
    monkeypatch.setattr(live_module, "DemoRunner", _FakeRunner)


def test_live_and_replay_share_the_final_summary(inline_worker):
    app = _app("live")
    app.button(key="run_live").click().run()
    assert not app.exception, [item.value for item in app.exception]
    live_labels = [metric.label for metric in app.metric]
    assert live_labels == ["Travel time", "Queue", "Waiting", "Throughput"]
    live_values = [metric.value for metric in app.metric]
    assert live_values == ["101.5 s", "9.25 veh", "150.0 s", "1500 veh/h"]
    assert "<td>live</td>" in _markdown_text(app)
    assert "This session" in _markdown_text(app)
    assert not app.button(key="replay_last").disabled

    # Replay the curated recording of the same combination: identical card path.
    app.button(key="replay_selected").click().run()
    assert not app.exception, [item.value for item in app.exception]
    replay_labels = [metric.label for metric in app.metric]
    assert replay_labels == live_labels
    from demo.data import load_replay

    summary = load_replay("hybrid", "medium", 9001, 300)["summary"]
    assert app.metric[0].value == f"{float(summary['mean_travel_time_s']):.1f} s"
    assert app.metric[1].value == f"{float(summary['mean_queue_total']):.2f} veh"
    assert "<td>replay</td>" in _markdown_text(app)
    assert "This session" in _markdown_text(app)


def test_replay_last_replays_the_finished_episode(inline_worker):
    app = _app("live")
    app.button(key="run_live").click().run()
    assert not app.exception
    app.button(key="replay_last").click().run()
    assert not app.exception
    assert [metric.label for metric in app.metric] == [
        "Travel time",
        "Queue",
        "Waiting",
        "Throughput",
    ]
    assert app.metric[0].value == "101.5 s"


def test_replay_uses_the_current_controller_label(inline_worker):
    app = _app("live")
    app.selectbox(key="live_controller").set_value("rl_only").run()
    app.button(key="replay_selected").click().run()
    assert not app.exception
    messages = [item.value for item in app.success]
    assert any("S0 DQN RL-only finished" in message for message in messages)
    assert not any("RL only finished" in message for message in messages)


def test_live_view_explanation_matches_the_layout():
    app = _app("live")
    text = _markdown_text(app)
    assert "Left:" not in text and "Right:" not in text
    assert "Top row:" in text
    assert "Below the buttons:" in text


# ---- Forecast ----------------------------------------------------------------


def test_forecast_filters_and_sl_selection_table():
    app = _app("forecast")
    assert len(app.metric) == 4
    labels = [item.label for item in app.selectbox]
    assert labels == [
        "Filter: scenario",
        "Filter: seed",
        "Filter: approach",
        "Sample row",
    ]
    text = _markdown_text(app)
    assert "What this is" in text
    assert "What this is not" in text
    assert any("All 12 SL candidates" in expander.label for expander in app.expander)
    assert "Validation-only" in text
    assert "Selected" in text
    assert "XGBoost" in text


def test_forecast_filter_narrows_the_sample_picker():
    app = _app("forecast")
    picker = app.selectbox(key="forecast_sample")
    all_options = list(picker.options)
    assert len(all_options) == 120
    app.selectbox(key="forecast_filter_scenario").set_value("low").run()
    assert not app.exception
    picker = app.selectbox(key="forecast_sample")
    assert 0 < len(picker.options) < len(all_options)
    assert all(option.startswith("low_seed") for option in picker.options)


# ---- Results -----------------------------------------------------------------


def test_results_summary_marks_the_best_values():
    app = _app("results")
    text = _markdown_text(app)
    captions = _caption_text(app)
    assert "★" in text
    assert "(best value)" in text
    assert "lower is better for travel time" in captions
    assert "higher is better for throughput" in captions
    assert "S0P DQN hybrid" in text
    assert "S0 + four 300 s predictions" in text
    assert "S0 DQN RL-only" in text
    from demo.data import best_controllers

    assert best_controllers("mean_travel_time_s") == ["hybrid"]
    assert best_controllers("mean_queue_total") == ["hybrid"]
    assert best_controllers("mean_waiting_total") == ["hybrid"]
    assert best_controllers("throughput_veh_per_h") == ["rl_only"]


def test_results_pair_selector_defaults_to_hybrid_vs_rl_only_travel():
    app = _app("results")
    assert app.selectbox(key="pair_a").value == "hybrid"
    assert app.selectbox(key="pair_b").value == "rl_only"
    assert app.selectbox(key="pair_metric").value == "Travel time"
    values = {metric.label: metric.value for metric in app.metric}
    assert values["Effect (A − B)"] == "-1.160 s"
    assert values["p (Wilcoxon)"] == "0.0448"
    assert values["Better cells (A)"] == "11/20"
    assert any("All six controller pairs" in expander.label for expander in app.expander)


def test_results_pair_selector_reverses_the_direction():
    app = _app("results")
    app.selectbox(key="pair_a").set_value("rl_only").run()
    app.selectbox(key="pair_b").set_value("hybrid").run()
    assert not app.exception
    values = {metric.label: metric.value for metric in app.metric}
    assert values["Effect (A − B)"] == "+1.160 s"
    assert values["Better cells (A)"] == "9/20"
    assert values["p (Wilcoxon)"] == "0.0448"


def test_results_names_the_nominal_gain_and_archived_old_result():
    app = _app("results")
    text = _markdown_text(app)
    assert "numerically ahead, not a robust win" in text
    assert "Bonferroni" in text
    assert "Why the hybrid changed" in text
    assert "17.388" in text and "360.124" in text and "120.546" in text
    assert "15.218" in text and "320.238" in text and "114.626" in text
    assert "results/before_state_redesign/" in text


def test_results_rl_selection_section():
    app = _app("results")
    text = _markdown_text(app)
    assert any("All 12 validation runs" in expander.label for expander in app.expander)
    assert any("Why DQN S0 and S0P were selected" in expander.label for expander in app.expander)
    assert "S0 DQN RL-only" in text
    assert "S0P DQN hybrid" in text
    assert "S1P DQN hybrid (previous)" in text
    assert "DQN S1" in text
    assert "Double DQN S0" in text
    assert "Double DQN S1" in text
    assert "Tabular Q-Learning S0" in text
    assert "Tabular Q-Learning S1" in text
    assert "SARSA S1" in text
    assert "REINFORCE S1" in text
    assert "Longest-queue-first" in text
    assert "Selected → RL-only" in text
    assert "Selected → hybrid" in text
    assert "Previous hybrid (archived)" in text
    assert "Validation-only" in text
    assert "not** the official held-out results" in text
    assert "Held-out results" in text
    assert "Why DQN S0 was selected" in text
    assert "Why the final hybrid uses S0P" in text


def test_forecast_explains_the_s0p_state():
    app = _app("forecast")
    text = _markdown_text(app)
    assert "S0P input" in text
    assert "7000–7003" in text
    assert "S2" not in text


# ---- Method & notation -------------------------------------------------------


def test_method_page_documents_states_and_features():
    app = _app("method")
    text = _markdown_text(app)
    for token in ("S0", "S1", "S0P", "S1P", "F0", "F1", "F2", "F3", "F4"):
        assert token in text
    assert "Four approach counts" in text
    assert "cross-direction imbalance" in text
    assert "weak ablation justification" in text


def test_reference_strip_switches_between_overview_method_and_data():
    app = _app("overview")
    assert any("Method & notation" in button.label for button in app.button)
    assert any("Data & artifacts" in button.label for button in app.button)

    app.button(key="secondary_nav_method").click().run()
    assert not app.exception
    assert app.session_state["demo_view"] == "method"

    app.button(key="secondary_nav_data").click().run()
    assert not app.exception
    assert app.session_state["demo_view"] == "data"

    app.button(key="secondary_nav_overview").click().run()
    assert not app.exception
    assert app.session_state["demo_view"] == "overview"


# ---- Data & artifacts --------------------------------------------------------


def test_data_page_documents_scope_splits_and_artifacts():
    app = _app("data")
    text = _markdown_text(app)
    for token in (
        "57,600",
        "38,400",
        "24,000",
        "9,600",
        "4,800",
        "7000–7003",
        "0.81%",
        "data/processed/sl_dataset.csv",
        "final_summary.csv",
        "docs/reproduction.md",
    ):
        assert token in text


def test_forecast_and_results_link_to_method():
    forecast_app = _app("forecast")
    assert any("F0–F4" in button.label for button in forecast_app.button)
    forecast_app.button(key="method_link_forecast").click().run()
    assert not forecast_app.exception
    assert forecast_app.session_state["demo_view"] == "method"

    results_app = _app("results")
    assert any("S0 and S0P" in button.label for button in results_app.button)
    results_app.button(key="method_link_results").click().run()
    assert not results_app.exception
    assert results_app.session_state["demo_view"] == "method"


def test_results_and_forecast_explain_their_difference():
    results_text = _markdown_text(_app("results"))
    forecast_text = _markdown_text(_app("forecast"))
    assert "Results vs Forecast" in results_text
    assert "Controller outcomes on the reserved held-out seeds" in results_text
    assert "not a controller evaluation" in forecast_text.lower()


# ---- Seed guard --------------------------------------------------------------


def test_no_reserved_seeds_in_any_selector():
    for view in VIEWS:
        app = _app(view)
        for widget in app.selectbox:
            for option in widget.options:
                assert option not in RESERVED_SEEDS
                assert str(option) not in {str(seed) for seed in RESERVED_SEEDS}
        for widget in app.segmented_control:
            for option in widget.options:
                assert str(option) not in {str(seed) for seed in RESERVED_SEEDS}


def test_live_seed_options_are_demo_seeds_only():
    app = _app("live")
    seeds = app.selectbox(key="live_seed").options
    assert tuple(str(seed) for seed in seeds) == ("9001", "9002", "9003", "9004")
    controllers = app.selectbox(key="live_controller").options
    from demo.config import CONTROLLERS

    assert tuple(controllers) == tuple(
        CONTROLLERS[key].one_line_label for key in CONTROLLER_ORDER
    )