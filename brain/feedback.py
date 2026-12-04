"""Staff feedback: quantity overrides on the daily plan and edits to the monthly menu draft.

Stored as CSV in feedback/<run>/ so they are easy to open in Excel:
    quantity_overrides.csv  date, meal, dish, suggested_kg, staff_kg, reason, entered_at
    menu_edits.csv          month, date, meal, old_dish, new_dish, action, reason, entered_at

How they are used:
    - menu edits: a dish staff keep removing gets a penalty in the next menu draft
    - overrides: retrain.py checks who was closer to what was actually served, the model or
      the staff. They are not used as training targets, because then the model would learn the
      staff's habits instead of the students' demand. Served kg is what the model learns from.
"""
from datetime import datetime

import pandas as pd

from utils import OUT_ROOT, run_name

OVERRIDE_COLS = ["date", "meal", "dish", "suggested_kg", "staff_kg", "reason", "entered_at"]
EDIT_COLS = ["month", "date", "meal", "old_dish", "new_dish", "action", "reason", "entered_at"]


def folder(data_dir, synthetic):
    d = OUT_ROOT / "feedback" / run_name(data_dir, synthetic)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _append(path, rows, cols):
    new = pd.DataFrame(rows)
    new["entered_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    new = new.reindex(columns=cols)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def add_overrides(data_dir, synthetic, rows):
    """rows: list of dicts with date, meal, dish, suggested_kg, staff_kg, reason."""
    return _append(folder(data_dir, synthetic) / "quantity_overrides.csv", rows, OVERRIDE_COLS)


def add_menu_edits(data_dir, synthetic, rows):
    """rows: list of dicts with month, date, meal, old_dish, new_dish, action (replace/remove/add), reason."""
    return _append(folder(data_dir, synthetic) / "menu_edits.csv", rows, EDIT_COLS)


def read(data_dir, synthetic, name):
    path = folder(data_dir, synthetic) / name
    cols = OVERRIDE_COLS if name == "quantity_overrides.csv" else EDIT_COLS
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)


def rejections(edits):
    """How many times staff took each dish out of a draft, per meal."""
    if edits.empty:
        return {}
    out = edits[edits["action"].isin(["replace", "remove"])]
    return out.groupby(["old_dish", "meal"]).size().to_dict()


def override_check(overrides, prod):
    """For past overrides: was the model or the staff closer to the served kg?"""
    if overrides.empty:
        return pd.DataFrame()
    served = prod[["date", "meal", "dish", "served_kg", "cooked_kg", "leftover_kg"]]
    d = overrides.merge(served, on=["date", "meal", "dish"], how="inner")
    if d.empty:
        return d
    d["model_error_kg"] = (d["suggested_kg"] - d["served_kg"]).abs()
    d["staff_error_kg"] = (d["staff_kg"] - d["served_kg"]).abs()
    d["closer"] = (d["model_error_kg"] < d["staff_error_kg"]).map({True: "model", False: "staff"})
    return d
