"""Rolling-origin backtests: train on everything before a month, test on that month.

With six months and backtest_months = 3 the folds are:
    train months 1-3 -> test month 4
    train months 1-4 -> test month 5
    train months 1-5 -> test month 6
The "recent" features inside a test month use the real values of earlier days, so these are
one-day-ahead forecasts, the same as the daily plan.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

import models
from utils import pinball, wape
from features import DEMAND_CATS, DEMAND_NUMS, HEAD_CATS, HEAD_NUMS

BASELINES = ["baseline_mean", "baseline_recent"]


def month_folds(dates, n_months, min_train_days):
    dates = pd.to_datetime(pd.Series(dates).dropna().unique())
    months = sorted(set(dates.to_period("M")))
    first = dates.min()
    folds = []
    for m in months[-n_months:]:
        start = m.start_time
        if (start - first).days < min_train_days:
            continue
        folds.append({"fold": str(m), "start": start.strftime("%Y-%m-%d"),
                      "end": m.end_time.strftime("%Y-%m-%d")})
    return folds


def split(df, fold):
    train = df[(df["date"] < fold["start"]) & df["target"].notna()]
    test = df[(df["date"] >= fold["start"]) & (df["date"] <= fold["end"]) & df["target"].notna()]
    return train, test


def run_headcount(hf, cfg):
    f = cfg["forecast"]
    folds = month_folds(hf["date"], f["backtest_months"], f["min_train_days"])
    rows, preds = [], []
    for fold in folds:
        train, test = split(hf, fold)
        for name in BASELINES + f["models"]:
            m = models.make(name, "headcount", HEAD_CATS, HEAD_NUMS, seed=f["seed"]).fit(train, train["target"])
            p = m.predict(test)
            rows.append({"fold": fold["fold"], "model": name, "wape": wape(test["target"], p),
                         "mae": float(np.mean(np.abs(test["target"] - p))), "n_test": len(test),
                         "n_train": len(train)})
            preds.append(pd.DataFrame({"fold": fold["fold"], "model": name, "date": test["date"].values,
                                       "meal": test["meal"].values, "actual": test["target"].values, "pred": p}))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def run_demand(df, cfg):
    f = cfg["forecast"]
    folds = month_folds(df["date"], f["backtest_months"], f["min_train_days"])
    rows, preds = [], []
    for fold in folds:
        train, test = split(df, fold)
        for name in BASELINES + f["models"]:
            m = models.make(name, "demand", DEMAND_CATS, DEMAND_NUMS, seed=f["seed"]).fit(train, train["target"])
            p = m.predict(test)
            kg_true = test["target"] * test["headcount"]
            kg_pred = p * test["headcount"]
            new = test["n_prev"].fillna(0) == 0
            rows.append({"fold": fold["fold"], "model": name, "wape": wape(kg_true, kg_pred),
                         "mae_kg": float(np.mean(np.abs(kg_true - kg_pred))),
                         "mae_g_per_head": float(np.mean(np.abs(test["target"] - p)) * 1000),
                         "n_test": len(test), "n_new_dish_rows": int(new.sum()), "n_train": len(train)})
            preds.append(pd.DataFrame({"fold": fold["fold"], "model": name, "date": test["date"].values,
                                       "meal": test["meal"].values, "dish": test["dish"].values,
                                       "headcount": test["headcount"].values,
                                       "actual_per_head": test["target"].values, "pred_per_head": p}))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def head_log_sigma(hf):
    """Spread of headcount errors per meal, from 'same meal last week' on past data.

    That simple rule is worse than the shipped headcount model, so the ranges come out a bit
    wide (on the safe side) rather than too narrow.
    """
    d = hf[hf["target"].notna() & hf["lag7"].notna() & (hf["lag7"] > 0)]
    err = np.log(d["target"] / d["lag7"])
    sig = err.groupby(d["meal"]).std()
    return sig.fillna(err.std()).to_dict()


def combine_kg(per_head, head, sigma, quantiles):
    """kg range from per-head quantiles and a headcount forecast with log-normal error.

    per_head: dict q -> array. Assumes the two errors are independent, so their spreads add
    as sqrt(a^2 + b^2) on the log scale.
    """
    qs = sorted(quantiles)
    stacked = np.sort(np.vstack([np.asarray(per_head[q], float) for q in qs]), axis=0)  # no crossing
    mid = stacked[qs.index(0.5)] if 0.5 in qs else stacked[0]
    mid = np.maximum(mid, 1e-6)
    out = {}
    for i, q in enumerate(qs):
        z = NormalDist().inv_cdf(q)
        dev_ph = np.log(np.maximum(stacked[i], 1e-6) / mid)
        dev_head = z * np.asarray(sigma, float)
        total = np.sign(z) * np.sqrt(dev_ph ** 2 + dev_head ** 2)
        out[q] = mid * np.asarray(head, float) * np.exp(total)
    return out


def run_quantiles(df, hf, head_preds, cfg):
    """Cook-kg ranges scored on served kg, using the forecast headcount (not the real one)."""
    f = cfg["forecast"]
    folds = month_folds(df["date"], f["backtest_months"], f["min_train_days"])
    rows = []
    hp = head_preds.set_index(["fold", "date", "meal"])["pred"] if len(head_preds) else pd.Series(dtype=float)
    for fold in folds:
        train, test = split(df, fold)
        sig = head_log_sigma(hf[hf["date"] < fold["start"]])
        sigma = test["meal"].map(sig).fillna(0.1).values
        keys = list(zip([fold["fold"]] * len(test), test["date"], test["meal"]))
        head = np.array([hp.get(k, np.nan) for k in keys])
        head = np.where(np.isnan(head), test["headcount"], head)
        kg_true = (test["target"] * test["headcount"]).values
        for method in ["empirical_quantile", "lightgbm"]:
            per_head = {}
            for q in cfg["quantiles"]:
                m = models.make(method, "demand", DEMAND_CATS, DEMAND_NUMS, seed=f["seed"], quantile=q)
                per_head[q] = m.fit(train, train["target"]).predict(test)
            kg = combine_kg(per_head, head, sigma, cfg["quantiles"])
            for q in cfg["quantiles"]:
                rows.append({"fold": fold["fold"], "method": method, "quantile": q,
                             "pinball_kg": pinball(kg_true, kg[q], q),
                             "coverage": float(np.mean(kg_true <= kg[q])), "n_test": len(test)})
    return pd.DataFrame(rows)


def choose(table, score="wape", margin=0.0):
    """Pick the model to ship. An ML model ships only if it beats the best baseline by `margin`."""
    mean = table.groupby("model")[score].mean()
    best_base = mean[mean.index.isin(BASELINES)].idxmin()
    ml = mean[~mean.index.isin(BASELINES)]
    best_ml = ml.idxmin() if len(ml) else None
    if best_ml is not None and ml[best_ml] < mean[best_base] - margin:
        return best_ml, mean
    return best_base, mean


def choose_quantile(qtable):
    mean = qtable.groupby("method")["pinball_kg"].mean()
    return mean.idxmin(), mean
