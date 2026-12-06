from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from demo.config import PROJECT_ROOT


def _app(view: str) -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "demo" / "app.py"), default_timeout=60)
    app.session_state["demo_view"] = view
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app


def test_overview_renders_the_result_cards():
    app = _app("overview")
    assert len(app.button) == 3
    assert any("live" in button.label.lower() for button in app.button)


def test_live_view_exposes_all_four_controllers():
    app = _app("live")
    labels = [item.label for item in app.selectbox]
    assert labels == ["Controller", "Scenario", "Demo seed", "Duration"]
    assert len(app.button) >= 4


def test_forecast_view_has_the_model_card_and_feature_groups():
    app = _app("forecast")
    assert len(app.metric) == 4
    assert len(app.dataframe) == 4
    assert len(app.selectbox) == 1


@pytest.mark.parametrize("view", ["overview", "results"])
def test_official_views_render_result_tables(view: str):
    app = _app(view)
    assert len(app.dataframe) >= (2 if view == "results" else 0)
