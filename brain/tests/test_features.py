import numpy as np
import pandas as pd

from features import DEMAND_NUMS, HEAD_NUMS, demand_features, headcount_features
from make_synthetic import generate
from clean_data import load_and_clean


def small_data(tmp_path, months=2):
    data = generate(months=months, seed=3)
    folder = tmp_path / "SYNTHETIC_small"
    folder.mkdir()
    for name, df in data.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    return load_and_clean(folder)


def test_no_future_data_in_features(tmp_path):
    d = small_data(tmp_path)
    prod = d["production"]
    cut = sorted(prod["date"].unique())[30]
    a = demand_features(prod)
    changed = prod.copy()
    later = changed["date"] >= cut
    changed.loc[later, "served_per_head"] = changed.loc[later, "served_per_head"] * 3
    changed.loc[later, "ran_out"] = ~changed.loc[later, "ran_out"]
    b = demand_features(changed)
    keep = a["date"] <= cut
    pd.testing.assert_frame_equal(a.loc[keep, DEMAND_NUMS], b.loc[keep, DEMAND_NUMS])

    meals = d["meals"]
    h1 = headcount_features(meals)
    m2 = meals.copy()
    m2.loc[m2["date"] >= cut, "headcount"] = 1
    h2 = headcount_features(m2)
    keep = h1["date"] <= cut
    pd.testing.assert_frame_equal(h1.loc[keep, HEAD_NUMS], h2.loc[keep, HEAD_NUMS])


def test_lag7_is_last_week(tmp_path):
    d = small_data(tmp_path)
    h = headcount_features(d["meals"]).set_index(["date", "meal"])
    m = d["meals"].set_index(["date", "meal"])["headcount"]
    date = sorted(d["meals"]["date"].unique())[20]
    week = (pd.Timestamp(date) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    if (week, "lunch") in m.index:
        assert h.loc[(date, "lunch"), "lag7"] == m.loc[(week, "lunch")]
