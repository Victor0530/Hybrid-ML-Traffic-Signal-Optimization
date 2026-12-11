"""Inline reference links back to the Method page."""

from __future__ import annotations

import streamlit as st

from demo.state import set_view


def method_link(key: str, label: str) -> None:
    """Render a text-link button that switches to the Method reference page.

    The key must be unique within the page. The button is styled by Streamlit's
    tertiary type so it reads as part of the surrounding caption rather than as
    another primary action.
    """
    if st.button(label, key=key, type="tertiary"):
        set_view("method")
        st.rerun()
