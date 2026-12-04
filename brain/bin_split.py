"""Split each meal's bin kg (plate scraps) across dishes, two ways, so they can be compared.

1. register only: for every meal, bin_kg = sum over dishes of rate(dish) * served_kg(dish).
   The rates are found with non-negative least squares over all meals, with a small pull
   towards the overall rate (bin_split.ridge_lambda) so rarely served dishes don't get wild
   values. Each meal's estimates are then scaled so they add up to that meal's bin_kg.
   Weak spot: dishes that are always served together (chapati with everything, say) can't be
   told apart. Those are listed as inseparable groups.

2. vision assisted: bin_kg x each vision class's share of the leftovers over the after-photos
   of that meal (plate_signal.csv, from vision/src/leftover_signal.py). Dishes in the same class are reported as a
   group, e.g. "Fryums; Jalebi", never split evenly.

Both are logged side by side per meal and class. On real data there is no true answer per
dish, so the comparison shows agreement, not accuracy. Accuracy needs a few meals where each
dish's scraps are weighed separately.
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls


def thali_rows(prod):
    return prod[prod["on_thali"] & prod["served_kg"].notna()]


def register_only(prod, meals, cfg):
    """Returns (rates per dish, estimates per dish per meal)."""
    c = cfg["bin_split"]
    rows = thali_rows(prod)
    # use only meals where every thali dish has a served kg and the bin was weighed
    complete = prod[prod["on_thali"]].groupby(["date", "meal"])["served_kg"].apply(lambda s: s.notna().all())
    m = meals[meals["bin_kg"].notna()].set_index(["date", "meal"])
    keys = [k for k in m.index if complete.get(k, False)]
    if len(keys) < 10:
        return pd.DataFrame(), pd.DataFrame()
    rows = rows.set_index(["date", "meal"]).loc[lambda x: x.index.isin(keys)].reset_index()
    A = rows.pivot_table(index=["date", "meal"], columns="dish", values="served_kg", aggfunc="sum").reindex(keys).fillna(0)
    b = m.loc[keys, "bin_kg"].values
    dishes = list(A.columns)

    r0 = b.sum() / A.values.sum()
    present = A.values > 0
    scale = np.array([A.values[present[:, j], j].mean() for j in range(len(dishes))])
    lam = np.sqrt(c["ridge_lambda"])
    A_aug = np.vstack([A.values, np.diag(lam * scale)])
    b_aug = np.concatenate([b, lam * scale * r0])
    rate, _ = nnls(A_aug, b_aug)

    groups = inseparable_groups(pd.DataFrame(present, columns=dishes))
    info = rows.groupby("dish")[["category", "vision_class"]].first()
    n_meals = present.sum(axis=0)
    rates = pd.DataFrame({"dish": dishes, "bin_rate": np.round(rate, 4), "n_meals": n_meals,
                          "mean_served_kg": np.round(scale, 2)})
    rates = rates.join(info, on="dish")
    rates["mean_bin_kg_when_served"] = np.round(rates["bin_rate"] * rates["mean_served_kg"], 2)
    rates["inseparable_group"] = rates["dish"].map(groups).fillna("")
    rates["low_data"] = rates["n_meals"] < c["min_meals"]
    rates["overall_rate"] = round(float(r0), 4)

    est = A.values * rate
    total = est.sum(axis=1, keepdims=True)
    scaled = np.where(total > 0, est / np.where(total > 0, total, 1) * b[:, None], 0)
    long = pd.DataFrame(scaled, index=A.index, columns=dishes).stack().rename("bin_kg_register_only").reset_index()
    long = long.rename(columns={"level_2": "dish"})
    long = long.merge(rows[["date", "meal", "dish", "vision_class", "served_kg"]], on=["date", "meal", "dish"])
    long["bin_kg_register_only"] = long["bin_kg_register_only"].round(3)
    return rates.sort_values("bin_rate", ascending=False).reset_index(drop=True), long


def inseparable_groups(present):
    """Dishes whose served/not-served pattern is identical over all meals."""
    pattern = {d: present[d].values.tobytes() for d in present.columns}
    by_pattern = {}
    for d, p in pattern.items():
        by_pattern.setdefault(p, []).append(d)
    out = {}
    for ds in by_pattern.values():
        if len(ds) > 1:
            label = "; ".join(sorted(ds))
            for d in ds:
                out[d] = label
    return out


def vision_assisted(prod, meals, signal, cfg, status=None):
    """bin kg per vision class from the after-photo leftover shares.

    Each class's share of the meal's leftovers is the sum of its area over the photos divided
    by the total leftover area, so a plate with more food left counts more. If the photos of a
    meal mix thali and whole-photo scales (photo_status.csv), areas aren't comparable and the
    plain mean of leftover_share per photo is used instead.
    Empty plates have no rows in plate_signal.csv; photo_status.csv gives the plate count.
    """
    if signal is None or signal.empty:
        return pd.DataFrame()
    c = cfg["bin_split"]
    s = signal[signal["conf"] >= c["vision_min_conf"]]
    bins = meals.set_index(["date", "meal"])["bin_kg"]
    served = thali_rows(prod)
    plates = {}
    scales = {}
    if status is not None and not status.empty:
        good = status[status["status"].isin(["ok", "empty"])]
        plates = good.groupby(["date", "meal"])["photo_id"].nunique().to_dict()
        scales = good.groupby(["date", "meal"])["scale_ref"].nunique().to_dict()
    rows = []
    for (date, meal), g in s.groupby(["date", "meal"]):
        n_plates = plates.get((date, meal), g["photo_id"].nunique())
        if n_plates < c["vision_min_photos"] or pd.isna(bins.get((date, meal), np.nan)):
            continue
        mixed = scales.get((date, meal), 1) > 1
        if mixed or g["area_frac"].isna().any():
            share = g.pivot_table(index="photo_id", columns="cls", values="leftover_share", aggfunc="sum").fillna(0).mean()
            how = "mean share per photo"
        else:
            share = g.groupby("cls")["area_frac"].sum()
            how = "area weighted"
        share = share / share.sum() if share.sum() > 0 else share
        level = g.groupby("cls")["leftover_level"].mean()
        with_left = g.groupby("cls")["photo_id"].nunique() / n_plates
        here = served[(served["date"] == date) & (served["meal"] == meal)]
        for cls, sh in share.items():
            dishes = "; ".join(sorted(here.loc[here["vision_class"] == cls, "dish"]))
            lv = level.get(cls, np.nan)
            rows.append({"date": date, "meal": meal, "vision_class": cls,
                         "dishes": dishes or "(no dish of this class on the register)",
                         "share": round(float(sh), 4), "bin_kg_vision": round(float(sh * bins[(date, meal)]), 3),
                         "mean_leftover_level": round(float(lv), 2) if pd.notna(lv) else np.nan,
                         "plates_with_leftover": round(float(with_left.get(cls, 0)), 3),
                         "n_plates": n_plates, "share_method": how})
    return pd.DataFrame(rows)


def side_by_side(reg_long, vis):
    """Both estimates per meal and vision class, for the meals that have both."""
    if reg_long.empty or vis.empty:
        return pd.DataFrame()
    reg = reg_long.groupby(["date", "meal", "vision_class"], as_index=False)["bin_kg_register_only"].sum()
    both = vis.merge(reg, on=["date", "meal", "vision_class"], how="left")
    both["bin_kg_register_only"] = both["bin_kg_register_only"].fillna(0).round(3)
    both["diff_kg"] = (both["bin_kg_vision"] - both["bin_kg_register_only"]).round(3)
    return both


def agreement(sbs):
    if sbs.empty:
        return pd.DataFrame()
    rows = []
    for cls, g in sbs.groupby("vision_class"):
        corr = g["bin_kg_vision"].corr(g["bin_kg_register_only"]) if len(g) > 2 else np.nan
        rows.append({"vision_class": cls, "meals": len(g),
                     "mean_kg_register_only": round(g["bin_kg_register_only"].mean(), 3),
                     "mean_kg_vision": round(g["bin_kg_vision"].mean(), 3),
                     "mean_abs_diff_kg": round(g["diff_kg"].abs().mean(), 3),
                     "correlation": round(corr, 3) if pd.notna(corr) else np.nan})
    return pd.DataFrame(rows)


def score_against_truth(sbs, truth, dish_class):
    """SYNTHETIC only: error of both methods against the generator's true bin kg per class."""
    t = truth.copy()
    t["vision_class"] = t["dish"].map(dish_class)
    t = t.dropna(subset=["vision_class"])
    t = t[t["vision_class"] != ""]
    t = t.groupby(["date", "meal", "vision_class"], as_index=False)["true_bin_kg"].sum()
    d = sbs.merge(t, on=["date", "meal", "vision_class"], how="inner")
    total = d["true_bin_kg"].sum()
    return pd.DataFrame([
        {"method": "register_only", "wape_vs_truth": round((d["bin_kg_register_only"] - d["true_bin_kg"]).abs().sum() / total, 4)},
        {"method": "vision_assisted", "wape_vs_truth": round((d["bin_kg_vision"] - d["true_bin_kg"]).abs().sum() / total, 4)},
    ]).assign(rows=len(d), is_synthetic=True)
