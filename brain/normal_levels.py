"""What a normal meal looks like, from the six months, and whether a given meal was normal.

    python mess_export.py            (first, makes data/campus/)
    python normal_levels.py

Writes outputs/six_months/:
    normal_levels.csv    p10 / median / p90 per meal, for the campus and for Tejas
    register_check.csv   every meal in data/real/register.csv against the Tejas levels

A meal is "low" below p10, "high" above p90, otherwise "normal". Use it on photo day: if that
day was high or low, the per-dish split from that day shouldn't be read as a usual day.

Campus = all halls together. Tejas levels only come from late August (that's when halls start
being written) and only for kitchen leftover, food sample and trim. The export has no plate
waste per hall, so Tejas plate waste can't be checked yet. A meal with nothing left over has no
row in the export, so the Tejas leftover levels lean a bit high.
"""
import pandas as pd

import loaders

CAMPUS = loaders.ROOT / "data" / "campus"
OUT = loaders.ROOT / "outputs" / "six_months"
# food sample is a fixed amount kept for food safety, so it's not checked
CHECK_TYPES = ["plate_waste", "kitchen_leftover", "trim_waste"]
MIN_MEALS = 10


def per_meal(reg):
    # one number per meal and record type (leftover rows are summed over dishes)
    return reg.groupby(["date", "meal", "term", "record_type"], as_index=False)["kg"].sum()


def levels(meals, scope):
    rows = []
    for (meal, term, rtype), g in meals.groupby(["meal", "term", "record_type"]):
        rows.append({"scope": scope, "meal": meal, "term": term, "record_type": rtype,
                     "n_meals": len(g), "p10": g["kg"].quantile(0.1), "median": g["kg"].median(),
                     "p90": g["kg"].quantile(0.9), "first_date": g["date"].min(), "last_date": g["date"].max()})
    out = pd.DataFrame(rows)
    out[["p10", "median", "p90"]] = out[["p10", "median", "p90"]].round(2)
    return out


def label(kg, row):
    if row is None:
        return "no level"
    if row["n_meals"] < MIN_MEALS:
        return "not enough data"
    if kg < row["p10"]:
        return "low"
    if kg > row["p90"]:
        return "high"
    return "normal"


def check(register, table, scope, term="term"):
    """register: rows in our register format. Each meal and record type gets a label."""
    t = table[(table["scope"] == scope) & (table["term"] == term)].set_index(["meal", "record_type"])
    reg = register[register["record_type"].isin(CHECK_TYPES)]
    meals = reg.groupby(["date", "meal", "record_type"], as_index=False)["kg"].sum()
    out = []
    for r in meals.itertuples():
        key = (r.meal, r.record_type)
        row = t.loc[key] if key in t.index else None
        out.append({"date": r.date, "meal": r.meal, "record_type": r.record_type, "kg": r.kg,
                    "scope": scope,
                    "normal_p10": None if row is None else row["p10"],
                    "normal_median": None if row is None else row["median"],
                    "normal_p90": None if row is None else row["p90"],
                    "label": label(r.kg, row)})
    return pd.DataFrame(out)


def run(campus=CAMPUS, out=OUT, register_file=loaders.ROOT / "data" / "real" / "register.csv"):
    campus_reg = pd.read_csv(campus / "campus_register.csv")
    halls = pd.read_csv(campus / "hall_register.csv")
    tejas = halls[halls["hall"] == "Tejas Hall"]

    table = pd.concat([levels(per_meal(campus_reg), "campus"), levels(per_meal(tejas), "tejas")],
                      ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "normal_levels.csv", index=False)

    reg = loaders.load_register(register_file)
    checked = check(reg, table, "tejas")
    checked.to_csv(out / "register_check.csv", index=False)
    print(f"normal_levels.csv: {len(table)} rows. register_check.csv: {len(checked)} rows, "
          f"labels {checked['label'].value_counts().to_dict()}")
    return table, checked


if __name__ == "__main__":
    run()
