"""Turn the mess waste website export (one xlsx per month) into our register format.

    python mess_export.py

Reads data/mess_raw/*.xlsx and writes to data/campus/:
    campus_register.csv   same columns as data/real/register.csv, but one meal = whole campus
    hall_register.csv     the same per hall, without plate waste (halls only start in late August)
    export_issues.csv     what was fixed or left out

Don't give campus_register.csv to run.py with Tejas photos, it's all halls together.

Notes on the export:
- dates are month/day/year
- Apr-Jul rows mostly don't say the meal. Each day is typed as dinner, lunch, breakfast and each
  block ends with its "Consumer Plate Waste" row, so the meal is taken from the position
  (only on days with 3 blocks). August, where the meal is written, follows the same order.
- Food Sample and Veg Trimmings are typed under "Catering Guarantee" too, they're split out
- data/campus/corrections.csv fixes typos, data/campus/calendar.csv marks term / break days
"""
from pathlib import Path

import numpy as np
import pandas as pd

import loaders

RAW = loaders.ROOT / "data" / "mess_raw"
OUT = loaders.ROOT / "data" / "campus"
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
POSITION = {0: "dinner", 1: "lunch", 2: "breakfast"}


def read_raw(raw):
    files = sorted(Path(raw).glob("*.xlsx"),
                   key=lambda p: MONTHS.index(p.stem.lower()) if p.stem.lower() in MONTHS else 99)
    if not files:
        raise loaders.InputError(f"no .xlsx files in {raw}")
    frames = []
    for f in files:
        df = pd.read_excel(f)
        df.columns = [str(c).strip() for c in df.columns]
        df["file"] = f.name
        df["file_row"] = np.arange(len(df)) + 2   # row number in excel, to check by hand
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    for c in ["Date", "Weight", "Unit", "Food Item", "Loss Reason", "Source"]:
        if c not in d.columns:
            raise loaders.InputError(f"column {c} missing in the export")
    for c in ["Food Item", "Loss Reason", "Source", "Unit"]:
        d[c] = d[c].fillna("").astype(str).str.strip()
    d["Weight"] = pd.to_numeric(d["Weight"], errors="coerce").astype(float)
    if d["Weight"].isna().any():
        raise loaders.InputError(f"{int(d['Weight'].isna().sum())} rows have no weight")
    if (d["Unit"].str.lower() != "kg").any():
        raise loaders.InputError("some rows are not in kg")
    d["date"] = pd.to_datetime(d["Date"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
    if d["date"].isna().any():
        raise loaders.InputError(f"can't read dates {list(d.loc[d['date'].isna(), 'Date'].unique()[:5])}")
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d


def apply_corrections(d, path, issues):
    if not Path(path).exists():
        return d
    fix = pd.read_csv(path, dtype=str, keep_default_na=False)
    for r in fix.itertuples():
        hit = (d["date"] == r.date) & (d["Food Item"] == r.item) & np.isclose(d["Weight"], float(r.old_kg))
        if hit.sum() == 0:
            issues.append(("WARN", r.date, "", f"correction not used, no row {r.item} {r.old_kg} kg"))
            continue
        d.loc[hit, "Weight"] = float(r.new_kg)
        issues.append(("INFO", r.date, "", f"{r.item} {r.old_kg} -> {r.new_kg} kg ({r.note})"))
    return d


def split_source(source):
    # 'Tejas Hall - Dinner' -> ('Tejas Hall', 'dinner'). Old rows have no hall.
    s = source.replace("Prithvi Hal ", "Prithvi Hall ").replace("Diner", "Dinner")
    meal = ""
    for m in ["breakfast", "lunch", "dinner"]:
        if m in s.lower():
            meal = m
    if "western" in s.lower():
        meal = "lunch"
    hall = s.split(" - ")[0].strip()
    if hall.lower() in ["breakfast", "lunch", "dinner", "catering/meeting/events", "kitchen",
                        "consumer plate waste"]:
        hall = "campus"
    return hall, meal


def add_meals(d, issues):
    parts = d["Source"].map(split_source)
    d["hall"] = [p[0] for p in parts]
    d["meal"] = [p[1] for p in parts]
    d["is_plate"] = d["Loss Reason"] == "Consumer Plate Waste"
    d.loc[d["is_plate"], "meal"] = ""

    # a block = rows up to and including a plate waste row.
    # a plate row right after another plate row is a repeat and stays in the same block
    d["block"] = 0
    d["repeat"] = False
    for date, g in d.groupby("date", sort=False):
        ends = g["is_plate"] & ~g["is_plate"].shift(1, fill_value=False)
        repeat = g["is_plate"] & ~ends
        d.loc[g.index, "block"] = (ends.cumsum().shift(1, fill_value=0) - repeat).values
        d.loc[g.index, "repeat"] = repeat.values
    d["meal_from"] = np.where(d["meal"] != "", "source", "")

    for date, g in d.groupby("date", sort=False):
        n_blocks = int((g["is_plate"] & ~g["repeat"]).sum())
        for b, blk in g.groupby("block"):
            written = sorted(set(blk["meal"]) - {""})
            if len(written) == 1:
                meal, how = written[0], "source"
            elif len(written) > 1:
                # most rows win, e.g. one lunch row typed inside the breakfast block
                meal = blk.loc[blk["meal"] != "", "meal"].value_counts().idxmax()
                how = "source"
                issues.append(("WARN", date, meal, f"block mixes meals {written}, plate waste given to {meal}"))
            elif n_blocks == 3 and b in POSITION:
                meal, how = POSITION[b], "position"
            else:
                meal, how = "", ""
            rows = blk.index[(blk["meal"] == "") | blk["is_plate"]]
            d.loc[rows, "meal"] = meal
            d.loc[rows, "meal_from"] = how
            if not meal:
                issues.append(("WARN", date, "", f"{len(blk)} rows ({blk['file'].iloc[0]} rows "
                               f"{blk['file_row'].min()}-{blk['file_row'].max()}) have no meal, the day has "
                               f"{n_blocks} plate rows. Left out"))
    return d


def record_type(row):
    if row["is_plate"]:
        return "plate_waste"
    if row["Food Item"] == "Food Sample":
        return "food_sample"
    if row["Food Item"] == "Veg Trimmings":
        return "trim_waste"
    return "kitchen_leftover"


def to_register(d, issues):
    d = d[d["meal"] != ""].copy()
    d["record_type"] = d.apply(record_type, axis=1)

    plate = d[d["record_type"] == "plate_waste"]
    dup = plate.duplicated(["date", "meal"], keep="first")
    for r in plate[dup].itertuples():
        issues.append(("WARN", r.date, r.meal, f"second plate waste row for this meal ({r.Weight} kg, "
                       f"{r.file} row {r.file_row}). Left out"))
    d = d.drop(plate[dup].index)

    # one row per meal for plate, trim and sample; leftover one row per mess category
    d["items"] = np.where(d["record_type"] == "kitchen_leftover", d["Food Item"], "")
    reg = d.groupby(["date", "meal", "record_type", "items"], as_index=False)["Weight"].sum()
    reg = reg.rename(columns={"Weight": "kg"})
    reg["kg"] = reg["kg"].round(2)
    how = d[d["record_type"] == "plate_waste"].set_index(["date", "meal"])["meal_from"]
    reg["reading_note"] = ["meal from row order" if how.get((a, b), "") == "position" else ""
                           for a, b in zip(reg["date"], reg["meal"])]
    reg["source_page"] = "mess export (campus)"
    reg["is_synthetic"] = False

    # every meal needs its plate_waste row, like the real register
    has_plate = set(zip(reg.loc[reg["record_type"] == "plate_waste", "date"],
                        reg.loc[reg["record_type"] == "plate_waste", "meal"]))
    no_plate = [k for k in zip(reg["date"], reg["meal"]) if k not in has_plate]
    for date, meal in sorted(set(no_plate)):
        issues.append(("WARN", date, meal, "no plate waste row for this meal, its other rows left out"))
    reg = reg[[k in has_plate for k in zip(reg["date"], reg["meal"])]]

    halls = d[(d["hall"] != "campus") & (d["record_type"] != "plate_waste")]
    halls = halls.groupby(["date", "meal", "hall", "record_type", "items"], as_index=False)["Weight"].sum()
    halls = halls.rename(columns={"Weight": "kg"})
    return reg, halls


def add_term(reg, path):
    reg["term"] = "term"
    if Path(path).exists():
        cal = pd.read_csv(path, dtype=str, keep_default_na=False)
        for r in cal.itertuples():
            reg.loc[(reg["date"] >= r.start) & (reg["date"] <= r.end), "term"] = r.term.strip().lower()
    return reg


def convert(raw=RAW, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    issues = []
    d = read_raw(raw)
    d = apply_corrections(d, out / "corrections.csv", issues)
    d = add_meals(d, issues)
    reg, halls = to_register(d, issues)
    reg = add_term(reg, out / "calendar.csv")
    halls = add_term(halls, out / "calendar.csv")
    order = {"breakfast": 0, "lunch": 1, "dinner": 2}
    reg = reg.sort_values(["date", "meal", "record_type"],
                          key=lambda s: s.map(order) if s.name == "meal" else s).reset_index(drop=True)
    cols = ["date", "meal", "record_type", "items", "kg", "reading_note", "source_page", "is_synthetic", "term"]
    reg[cols].to_csv(out / "campus_register.csv", index=False)
    halls.to_csv(out / "hall_register.csv", index=False)
    pd.DataFrame(issues, columns=["level", "date", "meal", "problem"]).to_csv(out / "export_issues.csv", index=False)
    n_meals = (reg["record_type"] == "plate_waste").sum()
    print(f"{len(d)} rows read -> {n_meals} meals in campus_register.csv, {len(issues)} issues (export_issues.csv)")
    return reg, halls


if __name__ == "__main__":
    convert()
