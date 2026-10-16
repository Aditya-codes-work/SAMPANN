"""Scoring against the known truth. Only possible on SYNTHETIC data."""
import pandas as pd

from served import norm


def split_error(dish_waste, truth):
    """Error of the area-share split vs the true kg, with an equal split as a baseline."""
    d = dish_waste.merge(truth, on=["date", "meal", "visual_class"], how="inner")
    d["n_classes"] = d.groupby(["date", "meal"])["visual_class"].transform("count")
    meal_kg = d.groupby(["date", "meal"])["true_kg"].transform("sum")
    d["naive_kg"] = meal_kg / d["n_classes"]
    out = {}
    for name, col in [("area_share", "est_plate_waste_kg"), ("naive_equal_split", "naive_kg")]:
        err = (d[col] - d["true_kg"]).abs()
        out[name] = {"mae_kg": round(err.mean(), 3),
                     "wape": round(err.sum() / d["true_kg"].sum(), 3),
                     "rows": len(d)}
    by_low = {}
    for low, g in d.groupby("low_sample"):
        err = (g["est_plate_waste_kg"] - g["true_kg"]).abs()
        by_low["low_sample" if low else "enough_plates"] = {
            "mae_kg": round(err.mean(), 3), "wape": round(err.sum() / g["true_kg"].sum(), 3), "rows": len(g)}
    out["area_share_by_sample"] = by_low
    return out, d


def detection(flags, planted):
    """Trend given to each planted dish, plus persistent flags on dishes that weren't planted."""
    rows = []
    for p in planted:
        hit = flags[flags["dish"].map(lambda s: norm(p) in [norm(x) for x in s.split(";")])]
        for r in hit.itertuples():
            rows.append({"planted": p, "dish_label": r.dish, "slot": r.slot, "trend": r.trend,
                         "identified_alone": ";" not in r.dish})
        if hit.empty:
            rows.append({"planted": p, "dish_label": "(not served)", "slot": "", "trend": "",
                         "identified_alone": False})
    det = pd.DataFrame(rows)
    planted_keys = {norm(p) for p in planted}
    false_pos = flags[(flags["trend"] == "persistent")
                      & ~flags["dish"].map(lambda s: bool(planted_keys & {norm(x) for x in s.split(";")}))]
    return det, false_pos
