"""Runs split -> trends -> suggestions and writes the output CSVs and run_report.md."""
from pathlib import Path

import pandas as pd

import loaders
from served import build_dish_lookup, class_conflicts, menu_match, served_dishes
from split import split_meals
from suggest import suggest
from trends import track


def load_reference(cfg):
    p = cfg["paths"]
    menu = loaders.load_menu(loaders.resolve(p["menu"]))
    overrides = pd.read_csv(loaders.resolve(p["dish_class_overrides"]))
    aliases = pd.read_csv(loaders.resolve(p["dish_aliases"]), dtype=str)
    special = pd.read_csv(loaders.resolve(p["special_meals"]))
    special["date"] = pd.to_datetime(special["date"]).dt.strftime("%Y-%m-%d")
    lookup = build_dish_lookup(menu, overrides)
    return lookup, aliases, special


def run(register, pairs, plates, cfg, out_dir, special=None, title="Brain run"):
    lookup, aliases, special_cfg = load_reference(cfg)
    special = special_cfg if special is None else special
    served = served_dishes(register, lookup, aliases, cfg)
    match = menu_match(served, cfg)
    dish_waste, meals = split_meals(register, served, pairs, plates, special, cfg)
    flags = suggest(track(dish_waste, cfg), served, lookup, cfg)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dish_waste.to_csv(out / "dish_plate_waste.csv", index=False)
    flags.to_csv(out / "dish_flags.csv", index=False)
    served.to_csv(out / "served_dishes.csv", index=False)
    (out / "run_report.md").write_text(
        report(title, register, served, match, meals, dish_waste, flags, special, lookup))
    return {"served": served, "match": match, "dish_waste": dish_waste, "meals": meals, "flags": flags}


def _md(df):
    if df.empty:
        return "(none)\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def report(title, register, served, match, meals, dish_waste, flags, special, lookup):
    synthetic = bool(dish_waste["is_synthetic"].any()) if len(dish_waste) else False
    special_keys = set(zip(special["date"], special["meal"]))
    low = match[match["low_match"]]
    unflagged_low = low[[(d, m) not in special_keys for d, m in zip(low["date"], low["meal"])]]
    unmatched = served[served["matched_by"] == "unmatched"]
    s = [f"# {title}{' (SYNTHETIC)' if synthetic else ''}\n"]
    if synthetic:
        s.append("**SYNTHETIC: at least one input (usually the plate measurements) is generated. "
                 "No number here describes the real mess.**\n")
    s.append(f"Register meals: {register[['date', 'meal']].drop_duplicates().shape[0]}. "
             f"Special meals excluded from trends: {len(special_keys & set(zip(meals['date'], meals['meal'])))}.\n")
    s.append("## Checks\n")
    s.append(f"- Register dishes matched through the alias table or the printed menu: "
             f"{(served['matched_by'] != 'unmatched').sum()} of {len(served)}. Unmatched: "
             f"{', '.join(unmatched['raw_item']) if len(unmatched) else 'none'}.\n")
    s.append(f"- Menu dish names with more than one class: {', '.join(class_conflicts(lookup)) or 'none'}.\n")
    s.append("- Meals where under half the dishes are on that day's printed menu: "
             + (", ".join(f"{d} {m} ({v:.0%})" for d, m, v in zip(low['date'], low['meal'], low['menu_match']))
                or "none") + ".\n")
    if len(unflagged_low):
        s.append("  - **Not listed as special; check whether they were:** "
                 + ", ".join(f"{d} {m}" for d, m in zip(unflagged_low['date'], unflagged_low['meal'])) + "\n")
    s.append("\n## Meals\n")
    s.append(_md(meals))
    s.append("\n## Trend labels\n")
    s.append(_md(flags["trend"].value_counts().rename_axis("trend").reset_index()) if len(flags) else "(none)\n")
    s.append("\n## Limits\n- Area share is used as mass share (density 1.0 for every class).\n"
             "- Assumes the bin holds only thali leftovers (not checked yet).\n"
             "- Per-dish kg can't be validated on real data: per-meal totals match by construction.\n"
             "- Trend thresholds are untuned placeholders.\n")
    return "".join(s)
