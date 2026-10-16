"""Generate SYNTHETIC register and plate data with a known true kg per class.

All rows have is_synthetic = true. Settings are in the `synthetic` section of config.yaml and
are assumptions. Only the plate-waste kg range per meal comes from the real register.
"""
import numpy as np
import pandas as pd

from served import norm


def plate_waste_ranges(real_register):
    pw = real_register[real_register["record_type"] == "plate_waste"]
    return pw.groupby("meal")["kg"].agg(["min", "max"]).to_dict("index")


def synthetic_register(lookup, ranges, cfg, rng):
    """Register rows following the printed menu. "/" alternatives are served on odd weeks."""
    s = cfg["synthetic"]
    start = pd.Timestamp(s["start_date"])
    rows = []
    for day_i in range(7 * s["weeks"]):
        date = start + pd.Timedelta(days=day_i)
        week = day_i // 7
        for meal in ["breakfast", "lunch", "dinner"]:
            menu = lookup[(lookup["day"] == date.day_name()) & (lookup["meal"] == meal)]
            dishes = []
            for _, slot in menu.groupby("slot_id", sort=True):
                alt = slot[slot["source"] == "alternative"]
                pick = alt if (week % 2 == 1 and len(alt)) else slot[slot["source"] == "item"]
                dishes.append(pick["dish"].iloc[0])
            dishes = list(dict.fromkeys(dishes))
            d = date.strftime("%Y-%m-%d")
            lo, hi = ranges[meal]["min"], ranges[meal]["max"]
            rows.append({"date": d, "meal": meal, "record_type": "plate_waste", "items": "",
                         "kg": round(float(rng.uniform(lo, hi)), 1), "is_synthetic": True})
            rows.append({"date": d, "meal": meal, "record_type": "kitchen_leftover",
                         "items": "; ".join(dishes), "kg": 0.0, "is_synthetic": True})
    return pd.DataFrame(rows)


def synthetic_plates(register, served, cfg, rng):
    """Returns (pairs, plates, true kg per class) for every meal in the register."""
    s = cfg["synthetic"]
    planted = {norm(x) for x in s["planted_dishes"]}
    a_lo, a_hi = s["area_before"]
    k = s["leftover_concentration"]
    pairs, plates, truth = [], [], []
    pw = register[register["record_type"] == "plate_waste"]
    for r in pw.itertuples():
        sv = served[(served["date"] == r.date) & (served["meal"] == r.meal) & served["emitted_class"].notna()]
        if sv.empty:
            continue
        means = {}
        for c, g in sv.groupby("emitted_class"):
            means[c] = float(np.mean([s["leftover_mean_planted"] if norm(d) in planted
                                      else s["leftover_mean_default"] for d in g["dish"]]))
        classes = sorted(means)
        M = s["plates_population"]
        taken = rng.random((M, len(classes))) < np.array([s["take_prob"].get(c, 0.8) for c in classes])
        before = rng.uniform(a_lo, a_hi, (M, len(classes))) * taken
        mu = np.array([means[c] for c in classes])
        lf = rng.beta(mu * k, (1 - mu) * k, (M, len(classes)))
        after = before * lf
        mass = (after * np.array([s["true_density"].get(c, 1.0) for c in classes])).sum(axis=0)
        for c, m in zip(classes, mass):
            truth.append({"date": r.date, "meal": r.meal, "visual_class": c,
                          "true_kg": r.kg * m / mass.sum() if mass.sum() > 0 else 0.0})

        n = int(rng.integers(s["plates_sampled"][0], s["plates_sampled"][1] + 1))
        for j, p in enumerate(rng.choice(M, size=n, replace=False)):
            pid = f"{r.date}_{r.meal}_P{j + 1:03d}"
            failed = rng.random() < s["p_failed_pair"] or not taken[p].any()
            pairs.append({"pair_id": pid, "date": r.date, "meal": r.meal,
                          "status": "failed" if failed else "ok", "scale_ref": s["scale_ref"],
                          "model_version": "synthetic-generator", "is_synthetic": True})
            if failed:
                continue
            for ci, c in enumerate(classes):
                if not taken[p, ci]:
                    continue
                b = max(0.0, before[p, ci] + rng.normal(0, s["mask_noise_sd"]))
                a = max(0.0, after[p, ci] + rng.normal(0, s["mask_noise_sd"]))
                qc = ("low_conf" if rng.random() < s["p_low_conf_row"]
                      else "after_gt_before" if a > b else "ok")
                plates.append({"pair_id": pid, "date": r.date, "meal": r.meal, "visual_class": c,
                               "area_before": round(b, 4), "area_after": round(a, 4),
                               "leftover_fraction": round(a / b, 4) if b > 0 else None,
                               "confidence": round(float(rng.uniform(0.5, 0.95)), 3),
                               "qc_flag": qc, "is_synthetic": True})
    return pd.DataFrame(pairs), pd.DataFrame(plates), pd.DataFrame(truth)
