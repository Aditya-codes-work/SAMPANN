"""Daily quantity plan: how many kg of each dish to cook for one meal.

    python plan_day.py --data data/real --date 2026-11-02 --meal lunch
    python plan_day.py --data data/real --date 2026-11-02 --meal lunch --headcount 410 --level 0.9

Dishes come from menu.csv for that date (or --dishes "Rajma masala; Plain rice; Chapati").
If --headcount is not given, the headcount model forecasts it. Needs retrain.py to have run.

Columns:
    served_p50/p80/p90_kg  range of what students will take
    cook_kg                the line at the chosen level (default P80)
    expected_leftover_kg   cook_kg minus the P50 served (what is likely left in the pot)
    expected_bin_kg        P50 served x the dish's bin rate (from insights.py, if it has run)
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from backtest import combine_kg
from clean_data import load_and_clean
from utils import banner, load_config, out_dir, resolve
from features import demand_features, headcount_features


def load_models(data_dir, synthetic):
    path = out_dir(data_dir, synthetic, "models") / "models.pkl"
    if not path.exists():
        raise SystemExit(f"No trained models in {path.parent}. Run retrain.py --data {data_dir} first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def future_rows(d, date, meal, dishes, special):
    info = d["dish_info"].set_index("key")
    rows = []
    for dish in dishes:
        k = " ".join(str(dish).strip().lower().split())
        if k in info.index:
            r = info.loc[k]
            name, cat, vc = r["dish"], r["category"], r["vision_class"]
        else:
            name, cat, vc = str(dish).strip(), "unknown", "other"
        rows.append({"date": date, "meal": meal, "weekday": pd.Timestamp(date).day_name(), "dish": name,
                     "category": cat, "vision_class": vc, "on_thali": vc != "", "special_day": special,
                     "served_per_head": np.nan, "usable": False, "cooked_kg": np.nan, "ran_out": False})
    return pd.DataFrame(rows)


def make_plan(data_dir, date, meal, headcount=None, level=None, dishes=None, special=None, d=None, cfg=None):
    cfg = cfg or load_config()
    d = d or load_and_clean(data_dir, cfg)
    syn = d["synthetic"]
    bundle = load_models(data_dir, syn)
    m = bundle["models"]
    level = level or cfg["plan"]["default_level"]
    if level not in cfg["quantiles"]:
        raise SystemExit(f"level must be one of {cfg['quantiles']}")

    hist = d["production"][d["production"]["date"] < date]
    meals_hist = d["meals"][d["meals"]["date"] < date]
    if dishes is None:
        menu = d["menu"]
        if menu is None:
            raise SystemExit("No menu.csv in the data folder, pass --dishes instead.")
        dishes = menu[(menu["date"] == date) & (menu["meal"] == meal)]["dish"].tolist()
        if not dishes:
            raise SystemExit(f"menu.csv has no dishes for {date} {meal}.")
    if special is None:
        given = d["meals"][(d["meals"]["date"] == date) & (d["meals"]["meal"] == meal)]
        special = given["special_day"].iloc[0] if len(given) else "normal"

    # headcount
    if headcount is None:
        row = pd.DataFrame([{"date": date, "meal": meal, "weekday": pd.Timestamp(date).day_name(),
                             "headcount": np.nan, "special_day": special}])
        hf = headcount_features(pd.concat([meals_hist, row], ignore_index=True))
        target = hf[(hf["date"] == date) & (hf["meal"] == meal)]
        head = float(np.round(m["headcount"].predict(target)[0]))
        sigma = bundle["head_sigma"].get(meal, 0.1)
        head_note = "forecast"
    else:
        head, sigma, head_note = float(headcount), 0.0, "entered by staff"

    fut = future_rows(d, date, meal, dishes, special)
    fut["headcount"] = head
    feats = demand_features(pd.concat([hist, fut], ignore_index=True), cfg["forecast"]["pop_window"])
    x = feats[(feats["date"] == date) & (feats["meal"] == meal)].reset_index(drop=True)

    point = m["demand"].predict(x)
    per_head = {q: m[f"q{q}"].predict(x) for q in cfg["quantiles"]}
    kg = combine_kg(per_head, np.full(len(x), head), np.full(len(x), sigma), cfg["quantiles"])

    plan = pd.DataFrame({"date": date, "meal": meal, "dish": x["dish"], "category": x["category"],
                         "headcount": head, "headcount_source": head_note,
                         "forecast_served_kg": np.round(point * head, 1)})
    for q in cfg["quantiles"]:
        plan[f"served_p{int(q * 100)}_kg"] = np.round(kg[q], 1)
    plan["level"] = f"P{int(level * 100)}"
    plan["cook_kg"] = np.round(kg[level], 1)
    plan["expected_leftover_kg"] = np.round(np.maximum(kg[level] - kg[0.5], 0), 1)

    rates_file = out_dir(data_dir, syn) / "bin_rates.csv"
    if rates_file.exists():
        rates = pd.read_csv(rates_file).set_index("dish")["bin_rate"]
        plan["expected_bin_kg"] = np.round(kg[0.5] * plan["dish"].map(rates).fillna(0).values, 2)
    else:
        plan["expected_bin_kg"] = np.nan
    notes = []
    for r in x.itertuples():
        if r.category == "unknown":
            notes.append("not in dish_info.csv, add it")
        elif pd.isna(r.n_prev) or r.n_prev == 0:
            notes.append("new dish: no history, uses the category average")
        elif r.n_prev < 3:
            notes.append("served fewer than 3 times before, low confidence")
        else:
            notes.append("")
    plan["note"] = notes
    plan["model_version"] = bundle["version"]
    plan["is_synthetic"] = syn
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--date", required=True)
    ap.add_argument("--meal", required=True, choices=["breakfast", "lunch", "dinner"])
    ap.add_argument("--headcount", type=float)
    ap.add_argument("--level", type=float)
    ap.add_argument("--dishes", help='"dish one; dish two" instead of reading menu.csv')
    ap.add_argument("--special", help="special_day value for that meal, e.g. exam, holiday")
    args = ap.parse_args()
    dishes = [x.strip() for x in args.dishes.split(";")] if args.dishes else None
    plan = make_plan(args.data, args.date, args.meal, args.headcount, args.level, dishes, args.special)
    folder = out_dir(resolve(args.data), bool(plan["is_synthetic"].iloc[0])) / "plans"
    folder.mkdir(exist_ok=True)
    path = folder / f"plan_{args.date}_{args.meal}.csv"
    plan.to_csv(path, index=False)
    print(banner(bool(plan["is_synthetic"].iloc[0])).replace("*", "").strip())
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(plan[["dish", "headcount", "served_p50_kg", "served_p80_kg", "served_p90_kg", "cook_kg",
                    "expected_leftover_kg", "expected_bin_kg", "note"]].to_string(index=False))
    print("saved", path)


if __name__ == "__main__":
    main()
