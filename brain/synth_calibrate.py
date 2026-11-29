"""Aggregate statistics of the real campus export that the SYNTHETIC generator is calibrated to.

    python synth_calibrate.py --window apr_jun     (for validation: Jul-Sep stays unseen)
    python synth_calibrate.py --window apr_sep     (for the final data, after validation)

Reads data/campus/waste_meals.csv and waste_items.csv (made by convert_mess.py, kept local) and
writes calibration/calibration_<window>.json. The JSON holds only campus-level aggregates (means,
spreads, weekday ratios, category shares, autocorrelation, hall spread as ratios), never rows,
dates of single meals or hall names, so it is safe to commit to a public repo.
"""
import argparse
import json

import numpy as np
import pandas as pd

from utils import resolve

WINDOWS = {"apr_jun": ("2026-04-01", "2026-06-30"), "apr_sep": ("2026-04-01", "2026-09-30")}
TARGETS = ["plate_waste_kg", "leftover_kg"]
MEALS = ["breakfast", "lunch", "dinner"]


def load_real(campus="data/campus"):
    folder = resolve(campus)
    meals = pd.read_csv(folder / "waste_meals.csv")
    items = pd.read_csv(folder / "waste_items.csv")
    return meals, items


def residuals(m):
    """log(actual / mean of its term x meal x weekday cell), one row per date x meal."""
    m = m.copy()
    m["weekday"] = pd.to_datetime(m["date"]).dt.day_name()
    for t in TARGETS:
        cell = m.groupby(["term", "meal"])[t].transform("mean")
        m[f"r_{t}"] = np.log(np.maximum(m[t], 0.1) / np.maximum(cell, 0.1))
    return m


def autocorr(series, lag):
    s = pd.Series(series).dropna()
    return float(s.autocorr(lag)) if len(s) > lag + 5 else float("nan")


def calibrate(window, campus="data/campus"):
    lo, hi = WINDOWS[window]
    meals, items = load_real(campus)
    m = meals[(meals["date"] >= lo) & (meals["date"] <= hi)].copy()
    it = items[(items["date"] >= lo) & (items["date"] <= hi)]

    levels = {}
    for (term, meal), g in m.groupby(["term", "meal"]):
        levels.setdefault(term, {})[meal] = {
            t: {"mean": round(float(g[t].mean()), 3), "sd": round(float(g[t].std(ddof=1)), 3)} for t in TARGETS}
        levels[term][meal]["n"] = int(len(g))

    term_days = m[m["term"] == "term"].copy()
    term_days["weekday"] = pd.to_datetime(term_days["date"]).dt.day_name()
    weekday = {}
    for t in TARGETS:
        daily = term_days.groupby(["date", "weekday"])[t].sum().reset_index()
        ratio = daily.groupby("weekday")[t].mean() / daily[t].mean()
        weekday[t] = {k: round(float(v), 4) for k, v in ratio.items()}

    # persistence: residual autocorrelation of the daily campus total (term days)
    r = residuals(m)
    persist = {}
    for t in TARGETS:
        day = r[r["term"] == "term"].groupby("date")[f"r_{t}"].mean().sort_index()
        full = day.reindex(pd.date_range(day.index.min(), day.index.max()).strftime("%Y-%m-%d"))
        persist[t] = {"lag1": round(autocorr(full, 1), 3), "lag7": round(autocorr(full, 7), 3),
                      "meal_resid_sd": round(float(r.loc[r["term"] == "term", f"r_{t}"].std()), 4),
                      "day_resid_sd": round(float(day.std()), 4)}
    corr = float(r[["r_plate_waste_kg", "r_leftover_kg"]].corr().iloc[0, 1])

    # leftover category shares (term days), mapped to menu categories with category_map.csv
    cmap = pd.read_csv(resolve("mappings/category_map.csv"), keep_default_na=False)
    cmap = cmap[cmap["used_for_leftover_share"] == "yes"].set_index("caterer_item")["menu_category"]
    lo_items = it[(it["reason"] == "Catering Guarantee") & it["item"].isin(cmap.index)]
    lo_items = lo_items.merge(m[["date", "meal", "term"]], on=["date", "meal"])
    lo_items = lo_items[lo_items["term"] == "term"]
    by_cat = lo_items.assign(cat=lo_items["item"].map(cmap)).groupby("cat")["kg"].sum()
    shares = {k: round(float(v), 4) for k, v in (by_cat / by_cat.sum()).sort_values(ascending=False).items()}

    # hall spread: only as ratios to the mean hall, from the hall-wise rows
    halls = it[(it["hall"] != "campus") & (it["reason"] == "Catering Guarantee") & it["item"].isin(cmap.index)]
    hall_spread = None
    if len(halls):
        per = halls.groupby(["hall", "date", "meal"])["kg"].sum().groupby("hall").mean()
        hall_spread = {"n_halls": int(len(per)), "min_over_mean": round(float(per.min() / per.mean()), 3),
                       "max_over_mean": round(float(per.max() / per.mean()), 3),
                       "mean_leftover_kg_per_hall_meal": round(float(per.mean()), 3),
                       "from": str(halls["date"].min())}

    # level of the last 28 days of term in the window, so data generated after the window starts
    # where the real data ends (only when the window ends in term)
    last = m[(m["term"] == "term") & (m["date"] > (pd.Timestamp(hi) - pd.Timedelta(days=28)).strftime("%Y-%m-%d"))]
    recent = None
    if last["date"].nunique() >= 14:
        recent = {meal: {t: round(float(g[t].mean()), 3) for t in TARGETS} for meal, g in last.groupby("meal")}

    return {"window": window, "dates": [lo, hi], "n_meals": int(len(m)), "recent_term_level": recent,
            "note": "Aggregates of the real campus export only. No rows, no hall names.",
            "levels": levels, "weekday_ratio_term": weekday, "persistence": persist,
            "resid_corr_plate_leftover": round(corr, 3), "leftover_category_share_term": shares,
            "hall_spread": hall_spread}


def load(window):
    path = resolve(f"calibration/calibration_{window}.json")
    if not path.exists():
        raise SystemExit(f"{path} missing. Run synth_calibrate.py --window {window} (needs data/campus).")
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=list(WINDOWS), default="apr_sep")
    args = ap.parse_args()
    cal = calibrate(args.window)
    out = resolve(f"calibration/calibration_{args.window}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(cal, indent=2))
    print(f"wrote {out} from {cal['n_meals']} real meals")


if __name__ == "__main__":
    main()
