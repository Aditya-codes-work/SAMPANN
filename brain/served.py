"""Which dishes were served at each meal, and their food class.

The served list comes from the register's kitchen_leftover rows, which name every dish
(including "Nil" ones). The printed menu can't be used directly because the "/" alternatives
don't switch together week to week.
"""
import pandas as pd


def norm(name):
    return " ".join(str(name).strip().lower().split())


def menu_meal_type(meal):
    # desserts are a separate row on the menu but go under dinner in the register
    return "dinner" if meal == "dessert" else meal


def build_dish_lookup(menu, overrides):
    """All dishes on the printed menu, including "/" alternatives, with their class."""
    rows = []
    for slot_id, r in menu.reset_index(drop=True).iterrows():
        meal_type = menu_meal_type(r["meal"])
        rows.append((slot_id, r["day"], meal_type, r["item"].strip(), r["visual_class"], "item"))
        if isinstance(r["alternatives"], str) and r["alternatives"].strip():
            rows.append((slot_id, r["day"], meal_type, r["alternatives"].strip(), r["visual_class"], "alternative"))
    df = pd.DataFrame(rows, columns=["slot_id", "day", "meal", "dish", "menu_class", "source"])
    ov = {norm(d): c for d, c in zip(overrides["dish"], overrides["menu_class"])}
    df["menu_class"] = [ov.get(norm(d), c) for d, c in zip(df["dish"], df["menu_class"])]
    df["key"] = df["dish"].map(norm)
    return df


def class_conflicts(lookup):
    """Dish names that end up with more than one class."""
    g = lookup.groupby("key")["menu_class"].nunique()
    return sorted(lookup[lookup["key"].isin(g[g > 1].index)]["dish"].unique())


def _resolver(lookup, aliases):
    by_key = (lookup.groupby("key")
              .agg(dish=("dish", "first"), menu_class=("menu_class", lambda s: s.mode().iloc[0])))
    al = aliases.fillna("")

    def resolve(raw, day, meal):
        k = norm(raw)
        hits = al[al["raw_name"].map(norm) == k]
        exact = hits[(hits["day"] == day) & (hits["meal"] == meal)]
        generic = hits[(hits["day"] == "") & (hits["meal"] == "")]
        hit = exact if len(exact) else generic
        if len(hit):
            h = hit.iloc[0]
            dish = h["dish"]
            cls = h["menu_class"] or (by_key.loc[norm(dish), "menu_class"] if norm(dish) in by_key.index else "unknown")
            return dish, cls, "alias"
        if k in by_key.index:
            return by_key.loc[k, "dish"], by_key.loc[k, "menu_class"], "menu"
        return str(raw).strip().capitalize(), "unknown", "unmatched"

    return resolve


def served_dishes(register, lookup, aliases, cfg):
    """One row per dish per meal, with its menu class and the vision class."""
    resolve = _resolver(lookup, aliases)
    to_emitted = cfg["menu_class_to_emitted"]
    off_thali = set(cfg["not_on_thali_classes"])
    menu_sets = lookup.groupby(["day", "meal"])["key"].apply(set).to_dict()

    rows = []
    kl = register[register["record_type"] == "kitchen_leftover"]
    for _, r in kl.iterrows():
        day = pd.Timestamp(r["date"]).day_name()
        for raw in [x for x in r["items"].split(";") if x.strip()]:
            dish, cls, how = resolve(raw, day, r["meal"])
            emitted = None if cls in off_thali else to_emitted.get(cls, "other")
            rows.append({
                "date": r["date"], "meal": r["meal"], "weekday": day,
                "raw_item": raw.strip(), "dish": dish, "menu_class": cls,
                "emitted_class": emitted, "matched_by": how,
                "on_menu_that_day": norm(dish) in menu_sets.get((day, r["meal"]), set()),
                "is_synthetic": bool(r["is_synthetic"]),
            })
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["date", "meal", "dish"]).reset_index(drop=True)


def menu_match(served, cfg):
    """Fraction of each meal's thali dishes that are on that day's printed menu."""
    on = served[served["emitted_class"].notna()]
    m = (on.groupby(["date", "meal"])["on_menu_that_day"].mean()
         .rename("menu_match").reset_index())
    m["low_match"] = m["menu_match"] < cfg["menu_match_warn_below"]
    return m
