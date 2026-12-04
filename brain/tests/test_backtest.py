import numpy as np
import pandas as pd

import backtest
from retrain import pick_with_champion


def table(scores):
    rows = []
    for model, vals in scores.items():
        for i, v in enumerate(vals):
            rows.append({"fold": f"f{i}", "model": model, "wape": v})
    return pd.DataFrame(rows)


def test_folds_train_before_test():
    dates = pd.date_range("2026-04-01", "2026-09-30").strftime("%Y-%m-%d")
    folds = backtest.month_folds(dates, 3, 45)
    assert [f["fold"] for f in folds] == ["2026-07", "2026-08", "2026-09"]
    df = pd.DataFrame({"date": dates, "target": 1.0})
    for f in folds:
        train, test = backtest.split(df, f)
        assert train["date"].max() < test["date"].min()


def test_ml_ships_only_if_it_beats_baseline():
    t = table({"baseline_mean": [0.10, 0.10], "baseline_recent": [0.12, 0.12], "lightgbm": [0.098, 0.098]})
    assert backtest.choose(t, margin=0.005)[0] == "baseline_mean"
    assert backtest.choose(t, margin=0.0)[0] == "lightgbm"
    t = table({"baseline_mean": [0.10], "baseline_recent": [0.12], "ridge": [0.08]})
    assert backtest.choose(t, margin=0.005)[0] == "ridge"


def test_champion_kept_unless_clearly_better():
    t = table({"baseline_mean": [0.10], "baseline_recent": [0.12], "ridge": [0.080], "lightgbm": [0.075]})
    assert pick_with_champion(t, "ridge", 0.005, 0.01)[0] == "ridge"       # only 0.005 better
    t = table({"baseline_mean": [0.10], "baseline_recent": [0.12], "ridge": [0.080], "lightgbm": [0.060]})
    assert pick_with_champion(t, "ridge", 0.005, 0.01)[0] == "lightgbm"
    t = table({"baseline_mean": [0.10], "baseline_recent": [0.12], "ridge": [0.099], "lightgbm": [0.11]})
    assert pick_with_champion(t, "ridge", 0.005, 0.01)[0] == "baseline_mean"  # ridge no longer beats baseline


def test_combine_kg_ranges():
    per_head = {0.5: np.array([0.10, 0.20]), 0.8: np.array([0.12, 0.19]), 0.9: np.array([0.13, 0.25])}
    kg = backtest.combine_kg(per_head, [400, 400], [0.0, 0.0], [0.5, 0.8, 0.9])
    # the second dish's P80 was below its P50; sorting fixes the crossing
    assert np.allclose(kg[0.5], [40, 76])
    assert np.all(kg[0.5] <= kg[0.8]) and np.all(kg[0.8] <= kg[0.9])
    wide = backtest.combine_kg(per_head, [400, 400], [0.1, 0.1], [0.5, 0.8, 0.9])
    assert np.all(wide[0.9] > kg[0.9])
    assert np.allclose(wide[0.5], kg[0.5])
