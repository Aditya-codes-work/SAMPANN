"""Convert the mess waste website export (one xlsx per month) into campus CSVs.

    python convert_mess.py --raw data/mess_raw --out data/campus

The export is for the whole campus, one row per weighing. It has no headcount, no cooked kg and
no dish names (only mess categories), so it can't go into meals.csv / production.csv. It goes
into its own files instead, which waste_model.py uses:

    waste_meals.csv   one row per date and meal: plate waste, cooked leftover, food sample, trim
    waste_items.csv   every weighing, cleaned: date, meal, hall, item, category, reason, kg
    issues.csv        what was fixed or dropped

Dates in the export are month/day/year (US), not day/month like the mess registers.
Meals: Aug-Sep rows say the meal in Source ("Tejas Hall - Dinner"). Apr-Jul rows mostly don't.
Every day is entered as dinner block, lunch block, breakfast block, each ending with one
"Consumer Plate Waste" row, so a block with no meal written gets it from its position
(only on days with exactly 3 blocks). Checked on August, where the meals are written.

corrections.csv (date, item, old_kg, new_kg, note) fixes typos before anything else.
calendar.csv (start, end, term) marks term / break / summer_sem days.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import resolve

MONTH_ORDER = ["january", "february", "march", "april", "may", "june", "july", "august",
               "september", "october", "november", "december"]
POSITION = {0: "dinner", 1: "lunch", 2: "breakfast"}
NOT_LEFTOVER = ["Food Sample", "Veg Trimmings"]


def read_raw(raw):
    files = sorted(Path(raw).glob("*.xlsx"),
                   key=lambda p: MONTH_ORDER.index(p.stem.lower()) if p.stem.lower() in MONTH_ORDER else 99)
    if not files:
        raise SystemExit(f"no .xlsx files in {raw}")
    frames = []
    for f in files:
        df = pd.read_excel(f)
        df.columns = [str(c).strip() for c in df.columns]
        df["file"] = f.name
        df["file_row"] = np.arange(len(df)) + 2   # excel row number, for checking by hand
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    need = ["Date", "Weight", "Unit", "Food Item", "Loss Reason", "Source"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise SystemExit(f"columns missing in the export: {missing}")
    for c in ["Food Item", "Food Item Category", "Loss Reason", "Source", "Unit"]:
        d[c] = d[c].fillna("").astype(str).str.strip()
    d["Weight"] = pd.to_numeric(d["Weight"], errors="coerce").astype(float)
    if d["Weight"].isna().any():
        raise SystemExit(f"{int(d['Weight'].isna().sum())} rows have no readable weight")
    if (d["Unit"].str.lower() != "kg").any():
        raise SystemExit(f"units other than kg in the export: {sorted(set(d['Unit']) - {'kg'})}")
    d["date"] = pd.to_datetime(d["Date"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
    if d["date"].isna().any():
        bad = d.loc[d["date"].isna(), "Date"].astype(str).unique()[:5]
        raise SystemExit(f"can't read these dates as month/day/year: {list(bad)}")
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d


def apply_corrections(d, path, issues):
    if not path.exists():
        return d
    fix = pd.read_csv(path, dtype=str, keep_default_na=False)
    for r in fix.itertuples():
        hit = (d["date"] == r.date) & (d["Food Item"] == r.item) & np.isclose(d["Weight"], float(r.old_kg))
        if hit.sum() == 0:
            issues.append(("WARN", r.date, "", f"correction not applied, no row {r.item} {r.old_kg} kg"))
            continue
        d.loc[hit, "Weight"] = float(r.new_kg)
        issues.append(("INFO", r.date, "", f"{r.item} {r.old_kg} -> {r.new_kg} kg ({r.note})"))
    return d


def split_source(source):
    """'Tejas Hall - Dinner' -> ('Tejas Hall', 'dinner'). Old rows have no hall and maybe no meal."""
    s = source.replace("Prithvi Hal ", "Prithvi Hall ").replace("Diner", "Dinner")
    meal = ""
    for m in ["breakfast", "lunch", "dinner", "snacks"]:
        if m in s.lower():
            meal = m
    if "western" in s.lower():
        meal = "lunch"
    hall = s.split(" - ")[0].strip()
    if hall.lower() in ["breakfast", "lunch", "dinner", "catering/meeting/events", "kitchen", "consumer plate waste"]:
        hall = "campus"
    return hall, meal


def add_meals(d, issues):
    parts = d["Source"].map(split_source)
    d["hall"] = [p[0] for p in parts]
    d["meal"] = [p[1] for p in parts]
    d["is_plate"] = d["Loss Reason"] == "Consumer Plate Waste"
    d.loc[d["is_plate"], "meal"] = ""
    d.loc[d["meal"] == "snacks", "meal"] = ""   # one row in the whole export

    # blocks: rows up to and including each plate waste row
    # a plate row right after another plate row is a repeat and stays in the same block
    d["block"] = 0
    for date, g in d.groupby("date", sort=False):
        ends = g["is_plate"] & ~g["is_plate"].shift(1, fill_value=False)
        repeat = g["is_plate"] & ~ends
        d.loc[g.index, "block"] = (ends.cumsum().shift(1, fill_value=0) - repeat).values
        d.loc[g.index, "repeat"] = repeat.values
    d["meal_from"] = np.where(d["meal"] != "", "source", "")
    for date, g in d.groupby("date", sort=False):
        n_blocks = int((g["is_plate"] & ~g["repeat"].astype(bool)).sum())
        for b, blk in g.groupby("block"):
            written = sorted(set(blk["meal"]) - {""})
            if len(written) == 1:
                meal, how = written[0], "source"
            elif len(written) > 1:
                # most rows win, e.g. one lunch row typed inside the breakfast block
                meal = blk.loc[blk["meal"] != "", "meal"].value_counts().idxmax()
                how = "source_mixed"
                issues.append(("WARN", date, meal, f"block {b} mixes meals {written}, plate waste given to {meal}"))
            elif n_blocks == 3 and b in POSITION:
                meal, how = POSITION[b], "position"
            else:
                meal, how = "", ""
            rows = blk.index[(blk["meal"] == "") | blk["is_plate"]]
            d.loc[rows, "meal"] = meal
            d.loc[rows, "meal_from"] = how
            if not meal:
                issues.append(("WARN", date, "", f"{len(blk)} rows (excel {blk['file'].iloc[0]} rows "
                               f"{blk['file_row'].min()}-{blk['file_row'].max()}) have no meal, day has "
                               f"{n_blocks} plate rows; left out"))
    return d


def build_meals(items, issues):
    plate = items[items["is_plate"]]
    dup = plate.duplicated(["date", "meal"], keep="first")
    for r in plate[dup].itertuples():
        issues.append(("WARN", r.date, r.meal, f"second plate waste row for this meal ({r.Weight} kg, "
                       f"{r.file} row {r.file_row}), left out"))
    plate = plate[~dup]
    rest = items[~items["is_plate"]]
    leftover = rest[(rest["Loss Reason"] == "Catering Guarantee") & ~rest["Food Item"].isin(NOT_LEFTOVER)]
    sample = rest[rest["Food Item"] == "Food Sample"]
    trim = rest[rest["Food Item"] == "Veg Trimmings"]
    meals = plate[["date", "meal", "Weight"]].rename(columns={"Weight": "plate_waste_kg"})
    for name, t in [("leftover_kg", leftover), ("food_sample_kg", sample), ("trim_kg", trim)]:
        s = t.groupby(["date", "meal"])["Weight"].sum().rename(name).reset_index()
        meals = meals.merge(s, on=["date", "meal"], how="left")
    halls = rest[rest["hall"] != "campus"].groupby(["date", "meal"])["hall"].nunique().rename("n_halls").reset_index()
    meals = meals.merge(halls, on=["date", "meal"], how="left")
    how = plate.set_index(["date", "meal"])["meal_from"]
    meals["meal_from"] = [how.get((a, b), "") for a, b in zip(meals["date"], meals["meal"])]
    meals[["leftover_kg", "food_sample_kg", "trim_kg"]] = meals[["leftover_kg", "food_sample_kg", "trim_kg"]].fillna(0).round(2)
    meals["n_halls"] = meals["n_halls"].fillna(0).astype(int)
    return meals


def add_term(meals, path, issues):
    meals["term"] = "term"
    if not path.exists():
        issues.append(("WARN", "", "", "no calendar.csv, every day marked as term"))
        return meals
    cal = pd.read_csv(path, dtype=str, keep_default_na=False)
    for r in cal.itertuples():
        inside = (meals["date"] >= r.start) & (meals["date"] <= r.end)
        meals.loc[inside, "term"] = r.term.strip().lower()
    return meals


def convert(raw, out):
    raw, out = resolve(raw), resolve(out)
    out.mkdir(parents=True, exist_ok=True)
    issues = []
    d = read_raw(raw)
    d = apply_corrections(d, out / "corrections.csv", issues)
    d = add_meals(d, issues)
    items = d[d["meal"] != ""].copy()
    meals = build_meals(items, issues)
    meals = add_term(meals, out / "calendar.csv", issues)
    meal_order = {"breakfast": 0, "lunch": 1, "dinner": 2}
    meals = meals.sort_values(["date", "meal"], key=lambda s: s.map(meal_order) if s.name == "meal" else s)
    meals.to_csv(out / "waste_meals.csv", index=False)

    keep = items[~items["is_plate"]].rename(columns={"Food Item": "item", "Food Item Category": "category",
                                                     "Loss Reason": "reason", "Weight": "kg"})
    keep["category"] = keep["category"].replace("", "none")
    keep[["date", "meal", "hall", "item", "category", "reason", "kg", "meal_from", "file", "file_row"]].to_csv(
        out / "waste_items.csv", index=False)
    pd.DataFrame(issues, columns=["level", "date", "meal", "problem"]).to_csv(out / "issues.csv", index=False)

    print(f"{len(d)} rows read, {len(items)} with a meal, {len(meals)} meals")
    print(f"meal taken from source: {(meals['meal_from'] == 'source').sum()}, "
          f"from position: {(meals['meal_from'] == 'position').sum()}")
    print(f"{len(issues)} issues, see {out / 'issues.csv'}")
    return meals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/mess_raw")
    ap.add_argument("--out", default="data/campus")
    args = ap.parse_args()
    convert(args.raw, args.out)


if __name__ == "__main__":
    main()
