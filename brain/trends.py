"""Label each dish persistent / one-off / normal / insufficient.

Uses share of the meal's plate waste instead of kg, since we have no attendance numbers.
Share is multiplied by the number of classes in the meal (waste index, 1.0 = an equal part)
so a 3-class breakfast and a 6-class lunch are comparable. An appearance counts as "above"
when the index is more than `margin` over the class median for that meal. The thresholds
in config.yaml are guesses for now.
"""
import pandas as pd

FLAG_COLS = ["dish", "slot", "period", "avg_waste_kg", "trend", "suggestion", "is_synthetic",
             "visual_class", "n_appearances", "n_above_in_last_n", "avg_share", "avg_waste_index", "class_median_index",
             "any_low_sample"]


def track(dish_waste, cfg):
    t = cfg["trends"]
    d = dish_waste[(~dish_waste["is_special"]) & (dish_waste["dish"] != "(not on register)")].copy()
    if d.empty:
        return pd.DataFrame(columns=FLAG_COLS)
    d["n_classes"] = d.groupby(["date", "meal"])["visual_class"].transform("count")
    d["waste_index"] = d["share"] * d["n_classes"]
    med = d.groupby(["meal", "visual_class"])["waste_index"].median().rename("class_median_index")
    d = d.join(med, on=["meal", "visual_class"])
    d["above"] = d["waste_index"] > d["class_median_index"] * (1 + t["margin"])

    rows = []
    for (dish, meal, cls), g in d.groupby(["dish", "meal", "visual_class"]):
        g = g.sort_values("date")
        last = g.tail(t["last_n"])
        n_above = int(last["above"].sum())
        if len(g) < t["min_appearances"]:
            trend = "insufficient"
        elif n_above >= t["m_above"]:
            trend = "persistent"
        elif n_above >= 1:
            trend = "one-off"
        else:
            trend = "normal"
        rows.append({
            "dish": dish, "slot": meal,
            "period": f"{g['date'].iloc[0]} to {g['date'].iloc[-1]}",
            "avg_waste_kg": round(g["est_plate_waste_kg"].mean(), 3),
            "trend": trend, "suggestion": "",
            "is_synthetic": bool(g["is_synthetic"].any()),
            "visual_class": cls, "n_appearances": len(g), "n_above_in_last_n": n_above,
            "avg_share": round(g["share"].mean(), 4),
            "avg_waste_index": round(g["waste_index"].mean(), 3),
            "class_median_index": round(float(g["class_median_index"].iloc[0]), 3),
            "any_low_sample": bool(g["low_sample"].any()),
        })
    return pd.DataFrame(rows, columns=FLAG_COLS)
