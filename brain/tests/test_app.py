"""The streamlit app loads and every tab draws without an error (needs streamlit installed)."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP = Path(__file__).resolve().parent.parent.parent / "app.py"


def test_app_tabs_draw():
    at = st_testing.AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    options = at.sidebar.selectbox[0].options
    # the v1/v2 folders, plus one generated v3 world if it exists (the others look the same)
    v3 = [f for f in options if "SYNTHETIC_v3_" in f][:1]
    for folder in [f for f in options if "SYNTHETIC_v3" not in f] + v3:
        # a fresh app per folder: AppTest keeps widget keys from earlier runs (e.g. log_day),
        # which breaks the next set_value when a tab hides its widgets for synthetic folders
        at = st_testing.AppTest.from_file(str(APP), default_timeout=300)
        at.run()
        at.sidebar.selectbox[0].set_value(folder).run()
        assert not at.exception, folder
        [b for b in at.button if b.label == "Make plan"][0].click().run()
        assert not at.exception, folder
    # the menu planner on the v3 world: plan a week
    if v3:
        [b for b in at.button if b.label == "Plan"][0].click().run()
        assert not at.exception
