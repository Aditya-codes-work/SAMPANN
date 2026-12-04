"""Read the template CSVs, check them and clean them.

    python clean_data.py --data data/real

Optional in the same folder: plate_signal.csv and photo_status.csv from vision/src/leftover_signal.py.
Writes outputs/<run>/clean/ with meals_clean.csv, production_clean.csv, menu_clean.csv
and issues.csv (every problem found, one row each). Read issues.csv after every import.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import (InputError, load_config, norm, out_dir, parse_dates, parse_kg, resolve,
                    to_bool)

MEALS_COLS = ["date", "meal", "headcount", "bin_kg", "special_day"]
PRODUCTION_COLS = ["date", "meal", "dish", "cooked_kg", "leftover_kg"]
MENU_COLS = ["date", "meal", "dish"]
SIGNAL_COLS = ["date", "meal", "photo_id", "cls", "area_frac", "leftover_level",
               "leftover_share", "conf", "model_version"]
STATUS_COLS = ["date", "meal", "photo_id", "status", "scale_ref", "n_classes", "model_version"]


class Issues:
    def __init__(self):
        self.rows = []

    def add(self, level, file, problem, date="", meal="", dish=""):
        self.rows.append({"level": level, "file": file, "date": date, "meal": meal,
                          "dish": dish, "problem": problem})

    def table(self):
        return pd.DataFrame(self.rows, columns=["level", "file", "date", "meal", "dish", "problem"])


def read_csv(path, cols, name):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise InputError(f"{name}: missing columns {missing}. See templates/ for the right header.")
    for c in df.columns:
        df[c] = df[c].str.strip()
    # blank lines at the end of excel exports
    df = df[~(df[cols] == "").all(axis=1)].reset_index(drop=True)
    return df


def fix_meals(df, cfg, name):
    aliases = {norm(k): v for k, v in cfg["meal_aliases"].items()}
    meal = df["meal"].map(norm)
    meal = meal.map(lambda m: aliases.get(m, m))
    bad = sorted(set(meal) - set(cfg["meals"]))
    if bad:
        raise InputError(f"{name}: unknown meal names {bad}. Add them to meal_aliases in config.yaml.")
    return meal


def synthetic_flag(tables):
    """True if the data is synthetic. Refuses a folder that mixes synthetic and real rows."""
    values = set()
    for df in tables:
        if df is not None and "is_synthetic" in df.columns and len(df):
            values |= set(to_bool(df["is_synthetic"]))
    if values == {True, False}:
        raise InputError("this data folder mixes synthetic and real rows. Never pad real data "
                         "with synthetic rows; keep them in separate folders.")
    return values == {True}


def load_mappings(cfg):
    info = pd.read_csv(resolve("mappings/dish_info.csv"), dtype=str, keep_default_na=False)
    aliases = pd.read_csv(resolve("mappings/dish_aliases.csv"), dtype=str, keep_default_na=False)
    for c in ["weekday", "meal"]:
        if c not in aliases.columns:
            aliases[c] = ""
    info["key"] = info["dish"].map(norm)
    if info["key"].duplicated().any():
        dups = info.loc[info["key"].duplicated(), "dish"].tolist()
        raise InputError(f"dish_info.csv lists these dishes twice: {dups}")
    if "vision_class" not in info.columns:
        info["vision_class"] = ""
    off = set(cfg["not_on_thali"])
    to_vision = cfg["category_to_vision"]
    vc = []
    for cat, given in zip(info["category"], info["vision_class"]):
        if given:
            vc.append(given)
        elif cat in off:
            vc.append("")
        else:
            vc.append(to_vision.get(cat, "other"))
    info["vision_class"] = vc
    return info, aliases


class DishNames:
    """Turns whatever the register wrote into one dish name from dish_info.csv."""

    def __init__(self, info, aliases):
        self.info = info.set_index("key")
        self.aliases = aliases.copy()
        self.aliases["key"] = self.aliases["raw_name"].map(norm)
        self.cache = {}

    def __call__(self, raw, weekday, meal):
        if (raw, weekday, meal) not in self.cache:
            self.cache[(raw, weekday, meal)] = self.lookup(raw, weekday, meal)
        return self.cache[(raw, weekday, meal)]

    def lookup(self, raw, weekday, meal):
        k = norm(raw)
        hits = self.aliases[self.aliases["key"] == k]
        exact = hits[(hits["weekday"] == weekday) & (hits["meal"] == meal)]
        loose = hits[(hits["weekday"] == "") & (hits["meal"] == "")]
        hit = exact if len(exact) else loose
        if len(hit):
            k = norm(hit["dish"].iloc[0])
            if k not in self.info.index:
                return hit["dish"].iloc[0], "unknown", "other", False
        if k in self.info.index:
            r = self.info.loc[k]
            return r["dish"], r["category"], r["vision_class"], True
        return str(raw).strip().capitalize(), "unknown", "other", False

    def add_columns(self, df, issues, name):
        out = [self(d, pd.Timestamp(dt).day_name(), m) for d, dt, m in zip(df["dish"], df["date"], df["meal"])]
        df["raw_dish"] = df["dish"]
        df["dish"] = [o[0] for o in out]
        df["category"] = [o[1] for o in out]
        df["vision_class"] = [o[2] for o in out]
        for raw, ok in zip(df["raw_dish"], [o[3] for o in out]):
            if not ok:
                issues.add("WARN", name, f"dish '{raw}' is not in mappings/dish_info.csv or dish_aliases.csv. "
                           "It is treated as a new dish (category 'unknown').", dish=raw)
        return df


def clean_meals(df, cfg, issues):
    df = df.copy()
    df["date"] = parse_dates(df["date"], "meals.csv")
    df["meal"] = fix_meals(df, cfg, "meals.csv")
    df["headcount"] = pd.to_numeric(df["headcount"], errors="coerce")
    low = df["headcount"] < cfg["cleaning"]["min_headcount"]
    for r in df[low].itertuples():
        issues.add("WARN", "meals.csv", f"headcount {r.headcount} looks wrong, ignored", r.date, r.meal)
    df.loc[low, "headcount"] = np.nan
    for r in df[df["headcount"].isna()].itertuples():
        issues.add("WARN", "meals.csv", "headcount missing: this meal can't be used for per-head numbers", r.date, r.meal)
    df["bin_kg"] = df["bin_kg"].map(parse_kg)
    df["special_day"] = df["special_day"].map(lambda s: norm(s) if str(s).strip() else "normal")
    dup = df.duplicated(["date", "meal"], keep="first")
    for r in df[dup].itertuples():
        issues.add("ERROR", "meals.csv", "meal entered twice, kept the first row", r.date, r.meal)
    df = df[~dup]
    df["weekday"] = pd.to_datetime(df["date"]).dt.day_name()
    keep = ["date", "meal", "weekday", "headcount", "bin_kg", "special_day"]
    extra = [c for c in df.columns if c not in keep + ["is_synthetic"]]
    return df[keep + extra].sort_values(["date", "meal"]).reset_index(drop=True)


def split_groups(df, issues):
    """Leftover written once for a group of dishes gets split by each dish's cooked kg."""
    if "leftover_group" not in df.columns:
        df["leftover_group"] = ""
    df["leftover_from_group"] = False
    grouped = df[df["leftover_group"] != ""]
    for (date, meal, g), rows in grouped.groupby(["date", "meal", "leftover_group"]):
        vals = rows["leftover_kg"].dropna().unique()
        if len(vals) > 1:
            issues.add("WARN", "production.csv", f"group {g} has different leftover values {list(vals)}, used the largest", date, meal)
        total = vals.max() if len(vals) else np.nan
        cooked = rows["cooked_kg"]
        idx = rows.index
        if cooked.isna().any() or cooked.sum() <= 0:
            df.loc[idx, "leftover_kg"] = np.nan
            issues.add("WARN", "production.csv", f"group {g}: can't split the leftover without cooked kg for every dish", date, meal)
        else:
            df.loc[idx, "leftover_kg"] = total * cooked / cooked.sum()
            df.loc[idx, "leftover_from_group"] = True
    return df


def clean_production(df, meals, names, cfg, issues):
    df = df.copy()
    df["date"] = parse_dates(df["date"], "production.csv")
    df["meal"] = fix_meals(df, cfg, "production.csv")
    for c in ["cooked_kg", "leftover_kg"]:
        df[c] = df[c].map(parse_kg)
        big = df[c] > cfg["cleaning"]["max_kg_per_dish"]
        for r in df[big].itertuples():
            issues.add("WARN", "production.csv", f"{c} = {getattr(r, c)} is too big, probably grams; set to blank",
                       r.date, r.meal, r.dish)
        df.loc[big, c] = np.nan
        neg = df[c] < 0
        for r in df[neg].itertuples():
            issues.add("ERROR", "production.csv", f"negative {c}, set to blank", r.date, r.meal, r.dish)
        df.loc[neg, c] = np.nan
    df = names.add_columns(df, issues, "production.csv")
    df = split_groups(df, issues)

    # the same dish twice in one meal (two batches, or two spellings of one dish)
    dup = df.duplicated(["date", "meal", "dish"], keep=False)
    if dup.any():
        for (date, meal, dish), _ in df[dup].groupby(["date", "meal", "dish"]):
            issues.add("WARN", "production.csv", "dish listed more than once in a meal, kg added up", date, meal, dish)
        first = {c: "first" for c in df.columns if c not in ["date", "meal", "dish", "cooked_kg", "leftover_kg"]}
        df = (df.groupby(["date", "meal", "dish"], as_index=False)
              .agg({"cooked_kg": lambda s: s.sum(min_count=1), "leftover_kg": lambda s: s.sum(min_count=1), **first}))

    bad = df["leftover_kg"] > df["cooked_kg"] + 1e-9
    for r in df[bad].itertuples():
        issues.add("ERROR", "production.csv", f"leftover {r.leftover_kg} kg is more than cooked {r.cooked_kg} kg; row not used",
                   r.date, r.meal, r.dish)
    df["bad_row"] = bad

    df = df.merge(meals[["date", "meal", "headcount", "special_day"]], on=["date", "meal"], how="left",
                  indicator=True)
    for (date, meal), _ in df[df["_merge"] == "left_only"].groupby(["date", "meal"]):
        issues.add("WARN", "production.csv", "no row for this meal in meals.csv", date, meal)
    df = df.drop(columns="_merge")
    df["special_day"] = df["special_day"].fillna("normal")
    df["weekday"] = pd.to_datetime(df["date"]).dt.day_name()

    df["served_kg"] = df["cooked_kg"] - df["leftover_kg"]
    df.loc[df["bad_row"], "served_kg"] = np.nan
    df["served_per_head"] = df["served_kg"] / df["headcount"]
    df["leftover_frac"] = df["leftover_kg"] / df["cooked_kg"].where(df["cooked_kg"] > 0)
    # leftover 0 means it may have run out, so served is only a lower bound of demand
    df["ran_out"] = (df["leftover_kg"] == 0) & (df["cooked_kg"] > 0)
    df["on_thali"] = df["vision_class"] != ""
    df = mark_outliers(df, cfg, issues)
    df["usable"] = df["served_per_head"].notna() & ~df["bad_row"] & ~df["is_outlier"]

    if df["cooked_kg"].isna().all():
        issues.add("ERROR", "production.csv", "no cooked_kg values at all: the demand forecast, daily plan and "
                   "register-only bin split need cooked kg")
    cols = ["date", "meal", "weekday", "dish", "category", "vision_class", "on_thali", "cooked_kg",
            "leftover_kg", "served_kg", "headcount", "served_per_head", "leftover_frac", "ran_out",
            "special_day", "leftover_from_group", "is_outlier", "bad_row", "usable", "raw_dish"]
    return df[cols].sort_values(["date", "meal", "dish"]).reset_index(drop=True)


def mark_outliers(df, cfg, issues):
    c = cfg["cleaning"]
    df["is_outlier"] = False
    for (dish, meal), g in df[df["served_per_head"].notna()].groupby(["dish", "meal"]):
        if len(g) < c["outlier_min_points"]:
            continue
        x = g["served_per_head"]
        med = x.median()
        mad = (x - med).abs().median()
        if mad <= 0:
            continue
        z = 0.6745 * (x - med) / mad
        out = z.abs() > c["outlier_z"]
        df.loc[g.index[out], "is_outlier"] = True
        for i in g.index[out]:
            r = df.loc[i]
            issues.add("WARN", "production.csv", f"served per head {r['served_per_head']:.3f} kg is far from this "
                       f"dish's usual {med:.3f}; left out of training", r["date"], meal, dish)
    return df


def clean_menu(df, names, cfg, issues):
    df = df.copy()
    df["date"] = parse_dates(df["date"], "menu.csv")
    df["meal"] = fix_meals(df, cfg, "menu.csv")
    df = names.add_columns(df, issues, "menu.csv")
    df["weekday"] = pd.to_datetime(df["date"]).dt.day_name()
    df = df.drop_duplicates(["date", "meal", "dish"])
    return df[["date", "meal", "weekday", "dish", "category", "vision_class"]].reset_index(drop=True)


def clean_signal(df, cfg, issues):
    df = df.copy()
    df["date"] = parse_dates(df["date"], "plate_signal.csv")
    df["meal"] = fix_meals(df, cfg, "plate_signal.csv")
    # leftover_level is blank until vision/src/make_reference.py has been run
    for c in ["area_frac", "leftover_level", "leftover_share", "conf"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df["leftover_level"].isna().all():
        issues.add("INFO", "plate_signal.csv", "leftover_level is blank everywhere (run vision make_reference.py); "
                   "the taken-not-eaten flag uses how often plates have leftovers instead")
    classes = set(cfg["category_to_vision"].values())
    unknown = sorted(set(df["cls"]) - classes)
    if unknown:
        raise InputError(f"plate_signal.csv: classes {unknown} are not in classes.yaml")
    bad = (df["leftover_share"] < 0) | (df["leftover_share"] > 1)
    if bad.any():
        issues.add("ERROR", "plate_signal.csv", f"{int(bad.sum())} rows with leftover_share outside 0-1, dropped")
    return df[~bad].reset_index(drop=True)


def clean_status(df, cfg):
    df = df.copy()
    df["date"] = parse_dates(df["date"], "photo_status.csv")
    df["meal"] = fix_meals(df, cfg, "photo_status.csv")
    df["status"] = df["status"].str.lower()
    return df


def missing_days(meals, issues):
    if meals.empty:
        return
    all_days = pd.date_range(meals["date"].min(), meals["date"].max()).strftime("%Y-%m-%d")
    gone = sorted(set(all_days) - set(meals["date"]))
    if gone:
        issues.add("INFO", "meals.csv", f"{len(gone)} days have no meals at all (holidays or not entered): "
                   + ", ".join(gone[:15]) + (" ..." if len(gone) > 15 else ""))


def folder_overrides(cfg, data_dir):
    """A data folder can carry cleaning.yaml to change cleaning limits for itself only.

    The SYNTHETIC v3 folders hold campus totals for 13 halls, so a dish can be well over the
    200 kg that would be a typo in one hall's register."""
    path = Path(data_dir) / "cleaning.yaml"
    if not path.exists():
        return cfg
    import copy
    import yaml
    cfg = copy.deepcopy(cfg)
    cfg["cleaning"].update(yaml.safe_load(path.read_text()) or {})
    return cfg


def load_and_clean(data_dir, cfg=None):
    """Returns a dict with meals, production, menu, signal, issues, synthetic."""
    cfg = cfg or load_config()
    data_dir = resolve(data_dir)
    cfg = folder_overrides(cfg, data_dir)
    issues = Issues()
    raw_meals = read_csv(data_dir / "meals.csv", MEALS_COLS, "meals.csv")
    raw_prod = read_csv(data_dir / "production.csv", PRODUCTION_COLS, "production.csv")
    raw_menu = read_csv(data_dir / "menu.csv", MENU_COLS, "menu.csv") if (data_dir / "menu.csv").exists() else None
    raw_signal = None
    if (data_dir / "plate_signal.csv").exists():
        raw_signal = read_csv(data_dir / "plate_signal.csv", SIGNAL_COLS, "plate_signal.csv")
    raw_status = None
    if (data_dir / "photo_status.csv").exists():
        raw_status = read_csv(data_dir / "photo_status.csv", STATUS_COLS, "photo_status.csv")
    synthetic = synthetic_flag([raw_meals, raw_prod, raw_menu, raw_signal, raw_status])

    info, aliases = load_mappings(cfg)
    names = DishNames(info, aliases)
    meals = clean_meals(raw_meals, cfg, issues)
    prod = clean_production(raw_prod, meals, names, cfg, issues)
    menu = clean_menu(raw_menu, names, cfg, issues) if raw_menu is not None else None
    signal = clean_signal(raw_signal, cfg, issues) if raw_signal is not None else None
    status = clean_status(raw_status, cfg) if raw_status is not None else None
    missing_days(meals, issues)
    for t in [meals, prod]:
        t["is_synthetic"] = synthetic
    return {"meals": meals, "production": prod, "menu": menu, "signal": signal, "photo_status": status,
            "issues": issues.table(), "synthetic": synthetic, "data_dir": data_dir, "dish_info": info}


def save_clean(d):
    folder = out_dir(d["data_dir"], d["synthetic"]) / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    d["meals"].to_csv(folder / "meals_clean.csv", index=False)
    d["production"].to_csv(folder / "production_clean.csv", index=False)
    if d["menu"] is not None:
        d["menu"].to_csv(folder / "menu_clean.csv", index=False)
    d["issues"].to_csv(folder / "issues.csv", index=False)
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    args = ap.parse_args()
    d = load_and_clean(args.data)
    folder = save_clean(d)
    p = d["production"]
    print(f"meals: {len(d['meals'])}  dish rows: {len(p)}  usable for training: {int(p['usable'].sum())}")
    print(f"dates: {d['meals']['date'].min()} to {d['meals']['date'].max()}  synthetic: {d['synthetic']}")
    counts = d["issues"]["level"].value_counts().to_dict()
    print(f"issues: {counts}  (see {folder / 'issues.csv'})")


if __name__ == "__main__":
    main()
