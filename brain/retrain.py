"""Backtest every model, pick what ships, fit it on all the data and save it.

    python retrain.py --data data/real

Use it for the first training and every monthly retrain. Rules:
    - an ML model ships only if it beats the best simple baseline (forecast.ship_margin)
    - a new model replaces the current one (the champion) only if it is better on the same
      backtest months by at least retrain.min_gain. Otherwise the champion stays.

Writes backtest tables and retrain_report.md to outputs/<run>/ and the models to models/<run>/.
"""
import argparse
import json
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

import backtest
import feedback
import models
from clean_data import load_and_clean, save_clean
from utils import banner, load_config, out_dir
from features import (DEMAND_CATS, DEMAND_NUMS, HEAD_CATS, HEAD_NUMS, demand_features,
                      headcount_features)


def pick_with_champion(table, prev, margin, min_gain):
    cand, mean = backtest.choose(table, margin=margin)
    if not prev or prev not in mean.index or prev == cand:
        return cand, mean, "new" if not prev else "same as before"
    best_base = mean[mean.index.isin(backtest.BASELINES)].min()
    if prev not in backtest.BASELINES and not mean[prev] < best_base - margin:
        return cand, mean, f"{prev} no longer beats the baseline, replaced"
    if mean[cand] < mean[prev] - min_gain:
        return cand, mean, f"{cand} beat the champion {prev} by more than {min_gain}"
    return prev, mean, f"champion {prev} kept ({cand} was not better by {min_gain})"


def fmt(table, cols):
    t = table.groupby("model")[cols].mean().sort_values(cols[0])
    lines = ["| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in t.iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    return "\n".join(lines)


def retrain(data_dir, cfg=None):
    cfg = cfg or load_config()
    d = load_and_clean(data_dir, cfg)
    save_clean(d)
    syn = d["synthetic"]
    out = out_dir(data_dir, syn)
    mdir = out_dir(data_dir, syn, "models")
    prod, meals = d["production"], d["meals"]
    if prod["usable"].sum() < 200 or meals["headcount"].notna().sum() < 60:
        raise SystemExit("Not enough data to train: need cooked kg, leftover kg and headcount for at least "
                         "a few weeks. Check outputs/<run>/clean/issues.csv.")

    f = cfg["forecast"]
    df = demand_features(prod, f["pop_window"])
    hf = headcount_features(meals)
    champ_file = mdir / "champion.json"
    prev = json.loads(champ_file.read_text()) if champ_file.exists() else {}

    print("backtesting headcount models...")
    ht, hp = backtest.run_headcount(hf, cfg)
    print("backtesting demand models...")
    dt, dp = backtest.run_demand(df, cfg)
    if ht.empty or dt.empty:
        raise SystemExit("Not enough months for a backtest (need min_train_days before the first test month).")
    head_name, head_mean, head_note = pick_with_champion(ht, prev.get("headcount", {}).get("model"),
                                                         f["ship_margin"], cfg["retrain"]["min_gain"])
    dem_name, dem_mean, dem_note = pick_with_champion(dt, prev.get("demand", {}).get("model"),
                                                      f["ship_margin"], cfg["retrain"]["min_gain"])
    print("backtesting quantile ranges...")
    qt = backtest.run_quantiles(df, hf, hp[hp["model"] == head_name], cfg)
    q_method, q_mean = backtest.choose_quantile(qt)

    for name, t in [("backtest_headcount", ht), ("backtest_demand", dt), ("backtest_quantiles", qt),
                    ("backtest_headcount_predictions", hp), ("backtest_demand_predictions", dp)]:
        t.assign(is_synthetic=syn).to_csv(out / f"{name}.csv", index=False)

    # fit what ships on all the data
    train_d = df[df["target"].notna()]
    train_h = hf[hf["target"].notna()]
    seed = f["seed"]
    fitted = {
        "headcount": models.make(head_name, "headcount", HEAD_CATS, HEAD_NUMS, seed).fit(train_h, train_h["target"]),
        "demand": models.make(dem_name, "demand", DEMAND_CATS, DEMAND_NUMS, seed).fit(train_d, train_d["target"]),
        # always keep a LightGBM model for the SHAP explanations, even if it doesn't ship
        "explain": models.make("lightgbm", "demand", DEMAND_CATS, DEMAND_NUMS, seed).fit(train_d, train_d["target"]),
    }
    for q in cfg["quantiles"]:
        fitted[f"q{q}"] = models.make(q_method, "demand", DEMAND_CATS, DEMAND_NUMS, seed, quantile=q).fit(
            train_d, train_d["target"])
    sigma = backtest.head_log_sigma(hf)
    version = datetime.now().strftime("%Y%m%d_%H%M")
    with open(mdir / "models.pkl", "wb") as fh:
        pickle.dump({"models": fitted, "head_sigma": sigma, "version": version, "synthetic": syn,
                     "trained_to": prod["date"].max()}, fh)

    champion = {
        "version": version, "synthetic": syn, "trained_to": prod["date"].max(),
        "headcount": {"model": head_name, "wape": round(float(head_mean[head_name]), 4)},
        "demand": {"model": dem_name, "wape": round(float(dem_mean[dem_name]), 4)},
        "quantile": {"method": q_method, "pinball_kg": round(float(q_mean[q_method]), 4)},
    }
    champ_file.write_text(json.dumps(champion, indent=2))
    reg = pd.DataFrame([{"version": version, "trained_to": champion["trained_to"],
                         "headcount_model": head_name, "headcount_wape": champion["headcount"]["wape"],
                         "demand_model": dem_name, "demand_wape": champion["demand"]["wape"],
                         "quantile_method": q_method, "headcount_note": head_note, "demand_note": dem_note,
                         "is_synthetic": syn}])
    reg_file = mdir / "registry.csv"
    if reg_file.exists():
        reg = pd.concat([pd.read_csv(reg_file), reg], ignore_index=True)
    reg.to_csv(reg_file, index=False)

    ov = feedback.override_check(feedback.read(data_dir, syn, "quantity_overrides.csv"), prod)
    write_report(out, syn, ht, dt, qt, champion, head_note, dem_note, ov, d)
    print(f"shipped: headcount={head_name}, demand={dem_name}, ranges={q_method}. Report: {out / 'retrain_report.md'}")
    return champion


def write_report(out, syn, ht, dt, qt, champ, head_note, dem_note, ov, d):
    folds = ", ".join(sorted(dt["fold"].unique()))
    q = qt.groupby(["method", "quantile"])[["pinball_kg", "coverage"]].mean().reset_index()
    qlines = ["| method | quantile | pinball kg | coverage |", "|---|---|---|---|"]
    for r in q.itertuples():
        qlines.append(f"| {r.method} | P{int(r.quantile * 100)} | {r.pinball_kg:.3f} | {r.coverage:.3f} |")
    p = d["production"]
    text = banner(syn) + f"""# Retrain report ({champ['version']})

Data: {d['meals']['date'].min()} to {d['meals']['date'].max()}, {len(d['meals'])} meals, {int(p['usable'].sum())} usable dish rows.
Test months (each trained only on the months before it): {folds}.
Rows where the dish ran out (leftover 0): {p['ran_out'].mean():.0%}. On those rows served kg is less than real demand, so forecasts lean low.

## Headcount (WAPE = total abs error / total actual, lower is better)
{fmt(ht, ['wape', 'mae'])}

Shipped: **{champ['headcount']['model']}**. {head_note}.

## Demand: served kg per head per dish (WAPE on kg, using the real headcount)
{fmt(dt, ['wape', 'mae_kg', 'mae_g_per_head'])}

Shipped: **{champ['demand']['model']}**. {dem_note}.

## Cook-kg ranges (using the forecast headcount)
Coverage = share of dish-meals where served kg was at or below that line. P80 should be near 0.80.

{chr(10).join(qlines)}

Shipped: **{champ['quantile']['method']}** (lowest average pinball loss).

## Staff overrides
"""
    if ov is None or ov.empty:
        text += "No overrides with matching actuals yet.\n"
    else:
        text += (f"{len(ov)} overrides with actuals. Model closer: {int((ov['closer'] == 'model').sum())}, "
                 f"staff closer: {int((ov['closer'] == 'staff').sum())}.\n")
    (out / "retrain_report.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    args = ap.parse_args()
    retrain(args.data)


if __name__ == "__main__":
    main()
