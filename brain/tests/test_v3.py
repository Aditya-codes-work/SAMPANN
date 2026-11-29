"""SYNTHETIC generator v3, menu engine, rule checks and the Gemini benchmark (no network)."""
import copy

import numpy as np
import pandas as pd
import pytest

import gemini_menu
import menu_engine
import synth_calendar
import synth_generate
from utils import load_config


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    cfg = copy.deepcopy(load_config())
    cfg["synthetic_v3"]["start"] = "2026-02-02"      # short window so the test is quick
    cfg["synthetic_v3"]["end"] = "2026-05-17"
    cfg["synthetic_v3"]["photos_from"] = "2026-05-01"
    sim, data = synth_generate.generate(7, "apr_sep", None, cfg)
    folder = tmp_path_factory.mktemp("data") / "SYNTHETIC_v3_test"
    synth_generate.write(folder, sim, data, 7, "apr_sep", None)
    return {"cfg": cfg, "sim": sim, "data": data, "folder": folder}


def test_calendar_has_assumed_autumn():
    cal = synth_calendar.build().set_index("date")
    assert cal.loc["2026-11-08", "festival"] == "Diwali"
    assert cal.loc["2026-10-15", "term"] == "term"
    assert cal.loc["2026-05-01", "source"] == "real"
    assert cal.loc["2025-05-01", "source"] == "assumed"


def test_every_row_is_synthetic(world):
    for name, df in world["data"].items():
        assert df["is_synthetic"].all(), name


def test_template_columns(world):
    d = world["data"]
    assert {"date", "meal", "headcount", "bin_kg", "special_day"} <= set(d["meals"].columns)
    assert {"date", "meal", "dish", "cooked_kg", "leftover_kg"} <= set(d["production"].columns)
    sig = d["plate_signal"]
    assert list(sig.columns[:9]) == ["date", "meal", "photo_id", "cls", "area_frac", "leftover_level",
                                     "leftover_share", "conf", "model_version"]
    assert np.allclose(sig.groupby("photo_id")["leftover_share"].sum(), 1, atol=0.01)
    assert sig["model_version"].str.startswith("SYNTHETIC_").all()


def test_term_means_match_calibration(world):
    c = world["data"]["campus_meals"]
    lv = world["sim"].p["targets"]
    term = c[(c["term"] == "term") & (c["special_day"].fillna("") == "")]
    for meal, g in term.groupby("meal"):
        assert abs(g["plate_waste_kg"].mean() / lv[meal]["plate_waste_kg"] - 1) < 0.15, meal


def test_halls_add_up(world):
    h = world["data"]["hall_meals"].groupby(["date", "meal"])[["plate_waste_kg", "leftover_kg"]].sum()
    c = world["data"]["campus_meals"].set_index(["date", "meal"])
    assert np.allclose(h["plate_waste_kg"], c.loc[h.index, "plate_waste_kg"], atol=0.5)
    assert world["data"]["hall_meals"]["hall"].nunique() == 13


def test_planted_dishes(world):
    p = world["data"]["TRUTH_dish_params"].set_index("dish")
    hw = p[p["planted"] == "high_waste"]
    assert len(hw) == 3
    assert (hw["waste_propensity"] > p["waste_propensity"].median()).all()


def test_week_plan_meets_rules(world):
    menu, rep = menu_engine.plan(world["folder"], "2026-05-04", 7, write=False)
    assert sum(rep["violations"].values()) == 0, rep["violations"]
    assert set(menu["meal"]) == {"breakfast", "lunch", "dinner"}
    assert (menu["cook_kg"] >= menu["served_p50_kg"]).all()
    assert any(c.startswith("cook_kg_Hall_") for c in menu.columns)


def test_locks_and_bans(world):
    menu, _ = menu_engine.plan(world["folder"], "2026-05-04", 7, write=False)
    some = menu[~menu["staple"]].iloc[0]
    locked = ("2026-05-06", "dinner", some["dish"])
    menu2, _ = menu_engine.plan(world["folder"], "2026-05-04", 7, write=False, locks=[locked],
                                bans=[menu[~menu["staple"]].iloc[1]["dish"]])
    assert ((menu2["date"] == locked[0]) & (menu2["meal"] == locked[1]) & (menu2["dish"] == locked[2])).any()
    assert menu[~menu["staple"]].iloc[1]["dish"] not in set(menu2["dish"])


def test_rule_checker_catches_problems(world):
    d = menu_engine.load(world["folder"])
    bad = pd.DataFrame({"date": ["2026-05-04", "2026-05-05", "2026-05-05"], "meal": ["lunch", "lunch", "lunch"],
                        "dish": ["Rajma masala", "Rajma masala", "Unicorn curry"]})
    v = menu_engine.check_rules(bad, world["cfg"], d, "2026-05-04")
    assert v["not_on_allowed_list"] == 1
    assert v["dish_on_consecutive_days"] >= 1


def test_simulator_prefers_engine_week(world):
    import menu_sim
    d = menu_engine.load(world["folder"])
    menu, _ = menu_engine.plan(world["folder"], "2026-05-04", 7, d=d, write=False)
    hist = d["menu"][d["menu"]["date"].isin(menu["date"].unique())]
    w_opt, _ = menu_sim.sim_score(world["sim"], menu)
    w_hist, _ = menu_sim.sim_score(world["sim"], hist)
    assert w_opt < w_hist


def test_gemini_benchmark_offline(world, monkeypatch):
    dates = pd.date_range("2026-05-04", periods=7).strftime("%Y-%m-%d")

    def fake(prompt, key=None, offline=False, model=None):
        assert "SYNTHETIC" in prompt
        menu = [{"date": x, "meal": m, "dishes": ["Chapati", "Dal makhani", "Made-up dish"]}
                for x in dates for m in ["breakfast", "lunch", "dinner"]]
        fc = [{"date": x, "meal": m, "plate_waste_kg": 60} for x in dates for m in ["breakfast", "lunch", "dinner"]]
        return {"menu": menu, "plate_waste_forecast": fc}, "gemini:test", True

    monkeypatch.setattr(gemini_menu, "ask", fake)
    table, det = gemini_menu.compare(world["folder"], "2026-05-04")
    t = table.set_index("method")
    assert t.loc["gemini:test", "dishes_not_on_allowed_list"] == 21
    assert t.loc["SAMPANN engine", "rule_violations"] == 0


def test_gemini_needs_key_or_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_menu, "CACHE_DIR", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(gemini_menu.GeminiError):
        gemini_menu.ask("hello", offline=True)
    with pytest.raises(gemini_menu.GeminiError):
        gemini_menu.ask("hello")
