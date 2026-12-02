"""The dashboard loads and every page draws without an error (needs streamlit installed)."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

ROOT = Path(__file__).resolve().parent.parent.parent
APP = ROOT / "app.py"
WORLD = ROOT / "brain" / "data" / "synthetic" / "SYNTHETIC_v3_seed7" / "meals.csv"


def _page(name):
    at = st_testing.AppTest.from_file(str(APP), default_timeout=300)
    at.query_params["page"] = name
    at.run()
    assert not at.exception, name
    return at


@pytest.mark.parametrize("name", ["home", "trends", "plates", "menu", "log"])
def test_pages_draw(name):
    _page(name)


def test_plate_meal_summary():
    at = _page("plates")
    at.segmented_control(key="pl_mode").set_value("Meal summary").run()
    assert not at.exception


@pytest.mark.skipif(not WORLD.exists(), reason="demo data not generated (cd brain && python run_v3.py --quick)")
def test_menu_week_month_and_hostel():
    at = _page("menu")
    [b for b in at.button if b.label == "Plan menu"][0].click().run()
    assert not at.exception and any("sp-menu" in m.value for m in at.markdown)
    at.selectbox(key="q_hall").set_value("Hostel M").run()
    assert not at.exception
    at = _page("menu")
    at.segmented_control(key="mn_mode").set_value("Month").run()
    [b for b in at.button if b.label == "Plan menu"][0].click().run()
    assert not at.exception


@pytest.mark.skipif(not WORLD.exists(), reason="demo data not generated (cd brain && python run_v3.py --quick)")
def test_log_save_replan_and_undo():
    before = WORLD.read_bytes()
    at = _page("log")
    try:
        [b for b in at.button if b.label == "Fill with example readings"][0].click().run()
        [b for b in at.button if b.label.startswith("Save and re-plan")][0].click().run()
        assert not at.exception
        assert any("re-planned" in s.value for s in at.success)
    finally:
        at2 = _page("log")
        [b for b in at2.button if b.label == "Undo all logged entries"][0].click().run()
    assert WORLD.read_bytes() == before
