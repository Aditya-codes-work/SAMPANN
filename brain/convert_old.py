"""Convert the v1 files (transcribed register 12-16 Oct, printed menu 1-15 Oct) to the new templates.

    python convert_old.py

Reads data/v1_format/ and writes:
    data/real/meals.csv, data/real/production.csv, data/real/menu.csv
    mappings/dish_info.csv, mappings/dish_aliases.csv  (only if they don't exist yet, use --force to redo)

The old register has no headcount and no cooked kg, so those columns stay blank. Use this file
as a worked example when you write the converter for the mess's six months of registers.
"""
import argparse

import pandas as pd

from utils import norm, resolve

OLD = resolve("data/v1_format")
MENU_START = "2026-10-01"   # the printed menu covers 1-15 Oct 2026, Thursday 1 Oct
MENU_DAYS = 15


def alias_lookup(aliases):
    al = aliases.fillna("")
    table = {}
    for r in al.itertuples():
        table[(norm(r.raw_name), r.day, r.meal)] = r.dish
    return table


def pick_name(raw, weekday, meal, table):
    k = norm(raw)
    return table.get((k, weekday, meal)) or table.get((k, "", "")) or raw.strip()


def build_dish_info(menu, aliases, overrides):
    table = alias_lookup(aliases)
    ov = {norm(d): c for d, c in zip(overrides["dish"], overrides["menu_class"])}
    rows = []
    for r in menu.itertuples():
        meal = "dinner" if r.meal == "dessert" else r.meal
        names = [r.item]
        if isinstance(r.alternatives, str) and r.alternatives.strip():
            names.append(r.alternatives)
        for raw in names:
            dish = pick_name(raw, r.day, meal, table)
            rows.append((dish, ov.get(norm(dish), r.visual_class)))
    for r in aliases.fillna("").itertuples():
        if r.menu_class:
            rows.append((r.dish, r.menu_class))
    df = pd.DataFrame(rows, columns=["dish", "category"])
    df["key"] = df["dish"].map(norm)
    info = df.groupby("key").agg(dish=("dish", "first"), category=("category", lambda s: s.mode().iloc[0]))
    info["vision_class"] = ""
    return info.sort_values("dish").reset_index(drop=True)


def convert_aliases(aliases):
    al = aliases.fillna("")
    al = al[al["raw_name"].map(norm) != al["dish"].map(norm)]
    out = pd.DataFrame({"raw_name": al["raw_name"], "dish": al["dish"], "weekday": al["day"],
                        "meal": al["meal"], "why": al["why"]})
    # common spellings seen in registers
    extra = [("chapathi", "Chapati", "", "", "spelling")]
    out = pd.concat([out, pd.DataFrame(extra, columns=out.columns)], ignore_index=True)
    return out.drop_duplicates(["raw_name", "weekday", "meal"]).reset_index(drop=True)


def convert_menu(menu, aliases):
    table = alias_lookup(aliases)
    rows = []
    for i in range(MENU_DAYS):
        date = pd.Timestamp(MENU_START) + pd.Timedelta(days=i)
        day = menu[menu["day"] == date.day_name()]
        for r in day.itertuples():
            meal = "dinner" if r.meal == "dessert" else r.meal
            note = f"alternative: {r.alternatives}" if isinstance(r.alternatives, str) and r.alternatives else ""
            dish = pick_name(r.item, r.day, meal, table)
            rows.append({"date": date.strftime("%Y-%m-%d"), "meal": meal, "dish": dish, "note": note})
    return pd.DataFrame(rows).drop_duplicates(["date", "meal", "dish"])


def convert_register(reg, special):
    special_keys = set(zip(special["date"], special["meal"]))
    meals, prod = [], []
    for (date, meal), g in reg.groupby(["date", "meal"], sort=False):
        kg = dict(zip(g["record_type"], g["kg"]))
        meals.append({"date": date, "meal": meal, "headcount": "", "bin_kg": kg.get("plate_waste", ""),
                      "special_day": "special meal" if (date, meal) in special_keys else "",
                      "trim_kg": kg.get("trim_waste", ""), "sample_kg": kg.get("food_sample", "")})
        n_group = 0
        for r in g[g["record_type"] == "kitchen_leftover"].itertuples():
            items = [x.strip() for x in str(r.items).split(";") if x.strip()]
            group = ""
            if len(items) > 1 and r.kg > 0:
                n_group += 1
                group = f"g{n_group}"
            for item in items:
                prod.append({"date": date, "meal": meal, "dish": item, "cooked_kg": "",
                             "leftover_kg": r.kg, "leftover_group": group,
                             "note": "" if pd.isna(r.reading_note) else r.reading_note})
    return pd.DataFrame(meals), pd.DataFrame(prod)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="also rewrite the mapping files")
    args = ap.parse_args()

    menu = pd.read_csv(OLD / "menu.csv")
    aliases = pd.read_csv(OLD / "dish_aliases.csv", dtype=str)
    overrides = pd.read_csv(OLD / "dish_class_overrides.csv")
    reg = pd.read_csv(OLD / "register.csv")
    special = pd.read_csv(OLD / "special_meals.csv")

    info_file = resolve("mappings/dish_info.csv")
    alias_file = resolve("mappings/dish_aliases.csv")
    if args.force or not info_file.exists():
        build_dish_info(menu, aliases, overrides).to_csv(info_file, index=False)
        print("wrote", info_file)
    if args.force or not alias_file.exists():
        convert_aliases(aliases).to_csv(alias_file, index=False)
        print("wrote", alias_file)

    out = resolve("data/real")
    out.mkdir(parents=True, exist_ok=True)
    meals, prod = convert_register(reg, special)
    meals.to_csv(out / "meals.csv", index=False)
    prod.to_csv(out / "production.csv", index=False)
    convert_menu(menu, aliases).to_csv(out / "menu.csv", index=False)
    print(f"wrote {len(meals)} meals, {len(prod)} dish rows and the 1-15 Oct menu to {out}")
    print("headcount and cooked_kg are blank because the old register doesn't have them")


if __name__ == "__main__":
    main()
