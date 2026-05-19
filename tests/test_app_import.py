"""Smoke test that the Streamlit app module imports."""

from __future__ import annotations


def test_app_imports() -> None:
    import app

    assert hasattr(app, "DEFAULT_INPAINT_RADIUS")
    assert app.DEFAULT_INPAINT_RADIUS == 4.0
