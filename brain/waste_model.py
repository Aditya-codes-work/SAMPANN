"""Campus waste mode: what the brain can learn from the mess export alone.

    python convert_mess.py          (once, or when new months come in)
    python waste_model.py --data data/campus

The export has no headcount and no cooked kg, so the demand forecast and the daily cooking
plan can't be trained on it. This script does what it can:
    - forecasts plate waste kg and cooked leftover kg per meal for the whole campus
      (same baselines, models and rolling backtests as the headcount model)
    - ranks the leftover categories and flags the ones going up (EWMA/CUSUM, term days only)
    - compares halls on leftover per meal (only from late August, when halls are written)
    - forecasts the next 7 days after the data ends, with P80/P90 from the backtest errors

All kg are campus totals, not per head. A month with fewer students looks like less waste, so
term/break/summer_sem from calendar.csv is a feature. Writes outputs/campus/ and models/campus/.
"""
import argparse
import json
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

import backtest
import flags
import models
from features import HEAD_NUMS, headcount_features
from utils import load_config, out_dir, resolve, wape

TARGETS = {"plate_waste_kg": "plate waste (bin)", "leftover_kg": "cooked leftover (pots)"}
CATS = ["meal", "weekday", "special_day"]   # special_day holds the term from calendar.csv


def load(data_dir):
    data_dir = resolve(data_dir)
    meals = pd.read_csv(data_dir / "waste_meals.csv")
    items = pd.read_csv(data_dir / "waste_items.csv")
    meals["weekday"] = pd.to_datetime(meals["date"]).dt.day_name()
    meals["special_day"] = meals["term"]
    return meals, items


def backtest_target(meals, target, cfg):
    hf = headcount_features(meals, col=target)
    hf["special_day"] = hf["special_day"].fillna("term")
    f = cfg["forecast"]
    folds = backtest.month_folds(hf["date"], f["backtest_months"], f["min_train_days"])
    rows, preds = [], []
    for fold in folds:
        train, test = backtest.split(hf, fold)
        for name in backtest.BASELINES + f["models"]:
            m = models.make(name, "headcount", CATS, HEAD_NUMS, seed=f["seed"]).fit(train, train["target"])
            p = m.predict(test)
            rows.append({"target": target, "fold": fold["fold"], "model": name,
                         "wape": wape(test["target"], p),
                         "mae_kg": float(np.mean(np.abs(test["target"] - p))),
                         "n_test": len(test), "n_train": len(train)})
            preds.append(pd.DataFrame({"target": target, "fold": fold["fold"], "model": name,
                                       "date": test["date"].values, "meal": test["meal"].values,
                                       "term": test["special_day"].values,
                                       "actual": test["target"].values, "pred": p}))
    return hf, pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def error_ratios(preds, model, cfg):
    """actual / predicted quantiles per meal from the backtest, for the P80 and P90 lines."""
    p = preds[(preds["model"] == model) & (preds["pred"] > 0)]
    p = p.assign(r=p["actual"] / p["pred"])
    out = {}
    for meal, g in p.groupby("meal"):
        out[meal] = {q: float(g["r"].quantile(q)) for q in cfg["quantiles"]}
    return out


def next_days(meals, target, model, ratios, cal_term, days=7):
    last = pd.Timestamp(meals["date"].max())
    future = []
    for i in range(1, days + 1):
        day = (last + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        for meal in ["breakfast", "lunch", "dinner"]:
            future.append({"date": day, "meal": meal, target: np.nan, "special_day": cal_term,
                           "weekday": pd.Timestamp(day).day_name()})
    both = pd.concat([meals[["date", "meal", target, "special_day", "weekday"]], pd.DataFrame(future)],
                     ignore_index=True)
    hf = headcount_features(both, col=target)
    fut = hf[hf["date"] > last.strftime("%Y-%m-%d")].copy()
    fut["p50"] = model.predict(fut)
    for q in [0.8, 0.9]:
        fut[f"p{int(q * 100)}"] = [p * ratios.get(m, {}).get(q, 1.0) for p, m in zip(fut["p50"], fut["meal"])]
    fut["target"] = target
    return fut[["target", "date", "weekday", "meal", "p50", "p80", "p90"]].round(1)


def category_tables(items, meals, cfg):
    lo = items[(items["reason"] == "Catering Guarantee") & ~items["item"].isin(["Food Sample", "Veg Trimmings"])]
    lo = lo.merge(meals[["date", "meal", "term"]], on=["date", "meal"], how="left")
    per_meal = lo.groupby(["date", "meal", "term", "item"], as_index=False)["kg"].sum()
    term = per_meal[per_meal["term"] == "term"]
    n_meals = len(meals[meals["term"] == "term"])
    summary = (term.groupby("item")["kg"].agg(meals_logged="count", total_kg="sum", mean_kg_when_logged="mean")
               .sort_values("total_kg", ascending=False).reset_index())
    summary["share_of_leftover"] = summary["total_kg"] / summary["total_kg"].sum()
    summary["logged_in_share_of_meals"] = summary["meals_logged"] / n_meals
    summary = summary.round(3)

    # flags on kg per meal when the category was logged, term days only (breaks would flag everything).
    # From late August each hall logs its own rows, with more categories per meal, so the kg per
    # category dropped on that day while the meal totals didn't. Only compare like with like.
    f = cfg["flags"]
    halls = items[items["hall"] != "campus"]
    if len(halls):
        term = term[term["date"] >= halls["date"].min()]
    term = term.sort_values("date")
    recent_from = (pd.Timestamp(term["date"].max()) - pd.Timedelta(days=f["recent_days"])).strftime("%Y-%m-%d")
    rows = []
    for (item, meal), g in term.groupby(["item", "meal"]):
        phase1 = g[g["date"] < recent_from]["kg"]
        if len(phase1) < f["min_points"] or (g["date"] >= recent_from).sum() == 0:
            continue
        sigma = flags.spread(phase1)
        if not sigma or np.isnan(sigma) or sigma <= 0:
            continue
        r = flags.chart(g[["date"]].assign(value=g["kg"].values), float(phase1.mean()), sigma, cfg, recent_from)
        if r:
            word = "more" if r["direction"] == "up" else "less"
            rows.append({"item": item, "meal": meal, "flag": f"leftover_{r['direction']}",
                         "detail": f"{word} left in the pots than usual since {r['first_alarm']} "
                                   f"(usual {phase1.mean():.1f} kg per meal, campus)", **r})
    fl = pd.DataFrame(rows).reindex(columns=["item", "meal", "flag", "detail", "first_alarm", "last_date",
                                             "ewma", "cusum_pos", "cusum_neg", "n_points"])
    return summary, fl


def hall_table(items):
    h = items[(items["hall"] != "campus") & (items["reason"] == "Catering Guarantee")
              & ~items["item"].isin(["Food Sample", "Veg Trimmings"])]
    if h.empty:
        return pd.DataFrame()
    per_meal = h.groupby(["hall", "date", "meal"], as_index=False)["kg"].sum()
    logged = items[items["hall"] != "campus"].groupby("hall")[["date", "meal"]].apply(
        lambda g: len(g.drop_duplicates())).rename("meals_logged")
    t = per_meal.groupby("hall")["kg"].agg(mean_leftover_kg_per_meal="mean", total_kg="sum")
    t = t.join(logged).sort_values("mean_leftover_kg_per_meal", ascending=False).reset_index()
    t["first_date"] = t["hall"].map(h.groupby("hall")["date"].min())
    return t.round(2)


def run(data_dir, cfg=None):
    cfg = cfg or load_config()
    meals, items = load(data_dir)
    out = out_dir(data_dir, False)
    mdir = out_dir(data_dir, False, "models")

    tables, all_preds, fitted, champ, forecasts = [], [], {}, {}, []
    cal_term = meals.sort_values("date")["special_day"].iloc[-1]
    for target in TARGETS:
        hf, t, p = backtest_target(meals, target, cfg)
        name, mean = backtest.choose(t, margin=cfg["forecast"]["ship_margin"])
        train = hf[hf["target"].notna()]
        fitted[target] = models.make(name, "headcount", CATS, HEAD_NUMS, seed=cfg["forecast"]["seed"]).fit(
            train, train["target"])
        ratios = error_ratios(p, name, cfg)
        champ[target] = {"model": name, "wape": round(float(mean[name]), 4),
                         "best_baseline": mean[mean.index.isin(backtest.BASELINES)].idxmin()}
        forecasts.append(next_days(meals, target, fitted[target], ratios, cal_term))
        tables.append(t)
        all_preds.append(p)
        if name == "lightgbm" or "lightgbm" in cfg["forecast"]["models"]:
            explain = models.make("lightgbm", "headcount", CATS, HEAD_NUMS, seed=cfg["forecast"]["seed"])
            fitted[f"explain_{target}"] = explain.fit(train, train["target"])

    bt = pd.concat(tables, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    fc = pd.concat(forecasts, ignore_index=True)
    bt.to_csv(out / "waste_backtest.csv", index=False)
    preds.to_csv(out / "waste_backtest_predictions.csv", index=False)
    fc.to_csv(out / "waste_forecast_next7.csv", index=False)

    # WAPE on term days only, since that is when the mess is full
    term_rows = []
    for (target, model), g in preds.groupby(["target", "model"]):
        g = g[g["term"] == "term"]
        if len(g):
            term_rows.append({"target": target, "model": model, "wape_term_days": round(wape(g["actual"], g["pred"]), 4),
                              "n": len(g)})
    term_bt = pd.DataFrame(term_rows)
    term_bt.to_csv(out / "waste_backtest_term_days.csv", index=False)

    shap_rows = []
    for target in TARGETS:
        m = fitted.get(f"explain_{target}")
        if m is None:
            continue
        hf = headcount_features(meals, col=target)
        rows = hf[hf["target"].notna()]
        contrib, _ = m.shap_values(rows)
        for feat, v in contrib.abs().mean().sort_values(ascending=False).items():
            shap_rows.append({"target": target, "feature": feat, "mean_abs_effect_kg": round(float(v), 2)})
    pd.DataFrame(shap_rows).to_csv(out / "waste_shap.csv", index=False)

    summary, cat_flags = category_tables(items, meals, cfg)
    summary.to_csv(out / "leftover_categories.csv", index=False)
    cat_flags.to_csv(out / "leftover_flags.csv", index=False)
    halls = hall_table(items)
    halls.to_csv(out / "halls.csv", index=False)

    version = datetime.now().strftime("%Y%m%d_%H%M")
    with open(mdir / "waste_models.pkl", "wb") as fh:
        pickle.dump({"models": fitted, "version": version, "trained_to": meals["date"].max()}, fh)
    champ.update({"version": version, "trained_to": meals["date"].max(), "synthetic": False})
    (mdir / "waste_champion.json").write_text(json.dumps(champ, indent=2))
    write_report(out, meals, bt, term_bt, champ, summary, cat_flags, halls, fc, pd.DataFrame(shap_rows))
    print(f"shipped: plate waste={champ['plate_waste_kg']['model']}, leftover={champ['leftover_kg']['model']}. "
          f"Report: {out / 'waste_report.md'}")
    return champ


def write_report(out, meals, bt, term_bt, champ, summary, cat_flags, halls, fc, shap):
    mean = bt.groupby(["target", "model"])[["wape", "mae_kg"]].mean().round(4).reset_index()
    folds = ", ".join(sorted(bt["fold"].unique()))
    by_fold = bt.pivot_table(index=["target", "model"], columns="fold", values="wape").round(3).reset_index()
    terms = meals.groupby("term")["plate_waste_kg"].agg(["count", "mean"]).round(1).reset_index()
    text = f"""# Campus waste report ({champ['version']})

REAL data: mess campus export, {meals['date'].min()} to {meals['date'].max()}, {len(meals)} meals.
All kg are campus totals (all halls). No headcount and no cooked kg, so nothing here is per head and
there is no cooking plan. Test months (each trained only on the months before it): {folds}.

## Meals per part of the year (calendar.csv)
{terms.to_markdown(index=False)}

## Backtests, mean WAPE over the test months (lower is better)
{mean.to_markdown(index=False)}

Per test month:
{by_fold.to_markdown(index=False)}

Term days only (the full mess):
{term_bt.to_markdown(index=False)}

Shipped: plate waste **{champ['plate_waste_kg']['model']}** (WAPE {champ['plate_waste_kg']['wape']}),
leftover **{champ['leftover_kg']['model']}** (WAPE {champ['leftover_kg']['wape']}).
An ML model ships only if it beats the best baseline by the ship margin in config.yaml.

## What moves the forecast (SHAP, LightGBM, kg)
{shap.to_markdown(index=False) if len(shap) else "none"}

## Cooked leftover by category, term days
{summary.head(12).to_markdown(index=False)}

Apr to late Aug is one campus row per category; after that each hall logs its own, with more
categories per meal. Meal totals stayed the same (about 31 kg either way) but the split between
categories shifted, so read the shares as rough.
meals_logged counts meals where the category had a leftover row. A category with nothing left (or
not on the menu) has no row, so we can't tell those apart without the menu.

## Leftover flags (last 30 days)
{cat_flags[['item', 'meal', 'flag', 'detail']].to_markdown(index=False) if len(cat_flags) else
 "No flags yet. They only use the hall-wise logging that started in late August, and need a few weeks of it "
 "before the last 30 days. Expect them once October's data is in."}

## Halls (only from late August)
{halls.to_markdown(index=False) if len(halls) else "No hall rows."}

## Next 7 days
{fc.to_markdown(index=False)}
"""
    (out / "waste_report.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/campus")
    args = ap.parse_args()
    run(args.data)


if __name__ == "__main__":
    main()
