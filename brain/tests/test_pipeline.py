"""End to end on a small SYNTHETIC history (4 months). Slow-ish: about half a minute."""
import json

import numpy as np
import pandas as pd
import pytest

import bin_split
import feedback
import flags
import insights
import make_menu
import paper_tables
import retrain
from clean_data import load_and_clean
from utils import load_config, out_dir
from make_synthetic import generate
from plan_day import make_plan


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data") / "SYNTHETIC_test"
    folder.mkdir()
    for name, df in generate(months=4, seed=11).items():
        df.to_csv(folder / f"{name}.csv", index=False)
    champ = retrain.retrain(folder)
    fl = insights.run(folder)
    return {"folder": folder, "champ": champ, "flags": fl, "out": out_dir(folder, True)}


def test_retrain_saves_models(run):
    c = run["champ"]
    assert c["synthetic"] is True
    allowed = {"baseline_mean", "baseline_recent", "lightgbm", "xgboost", "random_forest", "ridge"}
    assert c["demand"]["model"] in allowed and c["headcount"]["model"] in allowed
    mdir = out_dir(run["folder"], True, "models")
    assert (mdir / "models.pkl").exists()
    assert json.loads((mdir / "champion.json").read_text())["version"] == c["version"]
    assert "SYNTHETIC" in (run["out"] / "retrain_report.md").read_text()


def test_plan_ranges(run):
    menu = pd.read_csv(run["folder"] / "menu.csv")
    date = menu["date"].max()
    plan = make_plan(run["folder"], date, "lunch")
    assert len(plan) > 0
    assert (plan["served_p50_kg"] <= plan["served_p80_kg"]).all()
    assert (plan["served_p80_kg"] <= plan["served_p90_kg"]).all()
    assert (plan["cook_kg"] == plan["served_p80_kg"]).all()
    assert (plan["expected_leftover_kg"] >= 0).all()
    assert plan["is_synthetic"].all()
    p2 = make_plan(run["folder"], date, "lunch", headcount=300, level=0.9, dishes=["Plain rice", "Brand new dish"])
    assert (p2["headcount"] == 300).all()
    assert (p2["cook_kg"] == p2["served_p90_kg"]).all()
    assert "dish_info" in p2.set_index("dish").loc["Brand new dish", "note"]


def test_planted_high_bin_dishes_found(run):
    rates = pd.read_csv(run["out"] / "bin_rates.csv")
    top = set(rates.head(6)["dish"])
    planted = set(load_config()["synthetic"]["planted_high_bin"])
    assert len(planted & top) >= 2, rates.head(8)


def test_vision_split_adds_up(run):
    vis = pd.read_csv(run["out"] / "bin_vision.csv")
    meals = load_and_clean(run["folder"])["meals"].set_index(["date", "meal"])["bin_kg"]
    sums = vis.groupby(["date", "meal"])["bin_kg_vision"].sum()
    assert np.allclose(sums.values, meals.loc[sums.index].values, atol=0.01)
    sbs = pd.read_csv(run["out"] / "bin_side_by_side.csv")
    assert {"bin_kg_register_only", "bin_kg_vision", "diff_kg"} <= set(sbs.columns)


def test_blank_leftover_level(run):
    d = load_and_clean(run["folder"])
    sig = d["signal"].copy()
    sig["leftover_level"] = np.nan
    vis = bin_split.vision_assisted(d["production"], d["meals"], sig, load_config(), d["photo_status"])
    assert vis["mean_leftover_level"].isna().all()
    rows = flags.vision_flags(vis, load_config())
    assert all("level not set up" in r["detail"] for r in rows)


def test_inseparable_groups():
    present = pd.DataFrame({"Chapati": [1, 1, 1, 0], "Dal": [1, 1, 1, 0], "Rice": [1, 0, 1, 1]}).astype(bool)
    g = bin_split.inseparable_groups(present)
    assert g == {"Chapati": "Chapati; Dal", "Dal": "Chapati; Dal"}


def test_control_chart():
    cfg = load_config()
    f = cfg["flags"]
    calm = flags.ewma_cusum(np.zeros(30), f["ewma_lambda"], f["ewma_L"], f["cusum_k"], f["cusum_h"])
    assert not any(r[3] for r in calm)
    shifted = flags.ewma_cusum(np.r_[np.zeros(20), np.full(10, -2.0)], f["ewma_lambda"], f["ewma_L"],
                               f["cusum_k"], f["cusum_h"])
    assert any(r[3] for r in shifted[20:])


def test_menu_draft_rules(run):
    cfg = load_config()
    draft, summary = make_menu.make_draft(run["folder"], "2026-08")
    assert draft["is_synthetic"].all()
    assert draft["date"].str.startswith("2026-08").all()
    picked = draft[~draft["staple"]]
    d = load_and_clean(run["folder"])
    pattern, staples = make_menu.slot_pattern(d["production"], cfg, d["production"]["date"].max())
    for (date, meal, cat), g in picked.groupby(["date", "meal", "category"]):
        want = pattern[(meal, pd.Timestamp(date).day_name())].get(cat, 0)
        assert len(g) <= want
    # no dish twice at the same meal inside its window (the window is at least 1 day)
    for (dish, meal), g in picked.groupby(["dish", "meal"]):
        days = pd.to_datetime(g["date"]).sort_values()
        assert days.is_unique


def test_rejected_dish_costs_more(run):
    cfg = load_config()
    d = load_and_clean(run["folder"])
    rates = pd.read_csv(run["out"] / "bin_rates.csv")
    none = make_menu.dish_scores(d["production"], rates, pd.DataFrame(columns=feedback.EDIT_COLS), cfg)
    edits = pd.DataFrame([{"month": "2026-08", "date": "2026-08-01", "meal": "lunch", "old_dish": "Plain rice",
                           "new_dish": "Jeera rice", "action": "replace", "reason": "test"}])
    some = make_menu.dish_scores(d["production"], rates, edits, cfg)
    key = (none["dish"] == "Plain rice") & (none["meal"] == "lunch")
    if key.any():
        assert some.loc[key, "cost"].iloc[0] > none.loc[key, "cost"].iloc[0]


def test_feedback_and_approve(run):
    folder = run["folder"]
    draft, _ = make_menu.make_draft(folder, "2026-08")
    edited = draft.copy()
    first = edited.index[~edited["staple"]][0]
    old_dish = edited.at[first, "dish"]
    edited.at[first, "dish"] = "Brand new dish"
    n = make_menu.approve(folder, "2026-08", draft, edited, reason="test")
    assert n >= 1
    edits = feedback.read(folder, True, "menu_edits.csv")
    assert old_dish in set(edits["old_dish"])
    menu = pd.read_csv(folder / "menu.csv")
    assert "Brand new dish" in set(menu["dish"])
    feedback.add_overrides(folder, True, [{"date": "2026-07-01", "meal": "lunch", "dish": "Plain rice",
                                           "suggested_kg": 50, "staff_kg": 60, "reason": "test"}])
    assert len(feedback.read(folder, True, "quantity_overrides.csv")) == 1


def test_paper_tables(run):
    make_menu.make_draft(run["folder"], "2026-08")
    folder = paper_tables.build(run["folder"])
    for name in ["table1_headcount.md", "table2_demand.md", "table3_ranges.md", "fig1_demand_wape.png"]:
        assert (folder / name).exists()
    assert "SYNTHETIC" in (folder / "table2_demand.md").read_text()
