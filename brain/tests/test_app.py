"""The streamlit app loads and every tab draws without an error (needs streamlit installed)."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP = Path(__file__).resolve().parent.parent.parent / "app.py"


def test_app_tabs_draw():
    at = st_testing.AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    box = at.sidebar.selectbox[0]
    for folder in box.options:
        box.set_value(folder).run()
        assert not at.exception, folder
        [b for b in at.button if b.label == "Make plan"][0].click().run()
        assert not at.exception, folder
