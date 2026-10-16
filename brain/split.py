"""Split each meal's plate waste (kg) across classes by leftover area.

    share(c)  = sum of area_after(c) * density(c) / same summed over all classes
    est_kg(c) = plate_waste_kg * share(c)

Only pairs with status ok are used, and low_conf rows are dropped. after_gt_before rows are
kept since only area_after is used here. If several dishes share a class, the kg is
reported for the group (e.g. "Fryums; Jalebi") instead of being split evenly.
"""
import pandas as pd

OUTPUT_COLS = ["date", "meal", "dish", "visual_class", "est_plate_waste_kg", "method",
               "n_plates", "scale_ref", "low_sample", "is_synthetic",
               "share", "is_special"]
NOT_ON_REGISTER = "(not on register)"


def _scale_ref(values):
    u = sorted(set(values))
    return u[0] if len(u) == 1 else "mixed"


def split_meals(register, served, pairs, plates, special, cfg):
    """Returns (per-dish rows, per-meal summary)."""
    density = cfg["density"]
    min_plates = cfg["split"]["min_plates"]

    pw = register[register["record_type"] == "plate_waste"].set_index(["date", "meal"])
    ok_pairs = pairs[pairs["status"] == "ok"]
    rows = plates.merge(ok_pairs[["pair_id", "scale_ref"]], on="pair_id", how="inner")
    rows = rows[rows["qc_flag"] != "low_conf"]
    special_keys = set(zip(special["date"], special["meal"]))

    out, summary = [], []
    meals = sorted(set(pw.index) | set(zip(pairs["date"], pairs["meal"])))
    for date, meal in meals:
        mp = ok_pairs[(ok_pairs["date"] == date) & (ok_pairs["meal"] == meal)]
        mr = rows[(rows["date"] == date) & (rows["meal"] == meal)]
        sv = served[(served["date"] == date) & (served["meal"] == meal) & served["emitted_class"].notna()]
        n = len(mp)
        is_special = (date, meal) in special_keys
        info = {"date": date, "meal": meal, "n_plates": n, "is_special": is_special,
                "plate_waste_kg": None, "status": ""}
        if (date, meal) not in pw.index:
            info["status"] = "skipped: plate photos but no plate_waste row in register"
            summary.append(info)
            continue
        kg = float(pw.loc[(date, meal), "kg"])
        info["plate_waste_kg"] = kg
        if n == 0:
            info["status"] = "skipped: no usable plate pairs"
            summary.append(info)
            continue

        synthetic = bool(pw.loc[(date, meal), "is_synthetic"] or mp["is_synthetic"].any()
                         or mr["is_synthetic"].any())
        weighted = (mr.assign(w=mr["area_after"] * mr["visual_class"].map(density).fillna(1.0))
                    .groupby("visual_class")["w"].sum())
        total = weighted.sum()
        classes = sorted(set(weighted.index) | set(sv["emitted_class"]))
        info["status"] = "split" if total > 0 else "split: no food left on any sampled plate"
        summary.append(info)
        for c in classes:
            share = float(weighted.get(c, 0.0) / total) if total > 0 else 0.0
            dishes = list(dict.fromkeys(sv.loc[sv["emitted_class"] == c, "dish"]))
            out.append({
                "date": date, "meal": meal,
                "dish": "; ".join(dishes) if dishes else NOT_ON_REGISTER,
                "visual_class": c,
                "est_plate_waste_kg": round(kg * share, 3),
                "method": "area_share",
                "n_plates": n,
                "scale_ref": _scale_ref(mp["scale_ref"]),
                "low_sample": n < min_plates,
                "is_synthetic": synthetic,
                "share": round(share, 4),
                "is_special": is_special,
            })
    return pd.DataFrame(out, columns=OUTPUT_COLS), pd.DataFrame(summary)
