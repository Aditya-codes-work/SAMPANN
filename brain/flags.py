"""Control-chart flags per dish, plus bin-rate and vision flags.

EWMA and CUSUM run on standardised values in date order for each dish and meal:
    demand:   (served per head - forecast) from the backtest months, so a flag means students
              took clearly more or less than the model expected, not just "a high number"
    leftover: share of the cooked kg left in the pot, against the dish's own past

Centre and spread come from the points before the last flags.recent_days days (phase I), and
only alarms inside those recent days are reported (phase II). Centring on the dish's own past
error means a dish the model always gets a bit wrong isn't flagged; a flag means a change.
    EWMA:  z_t = lam * x_t + (1 - lam) * z_(t-1), alarm when |z_t| > L * sqrt(lam / (2 - lam))
    CUSUM: S+ = max(0, S+ + x - k), S- = max(0, S- - x - k), alarm when either is above h
"""
import numpy as np
import pandas as pd


def spread(x):
    # plain standard deviation: the MAD came out too small for leftover shares, which have
    # many zeros (ran out), and gave too many false alarms
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) >= 2 else np.nan


def ewma_cusum(z, lam, L, k, h):
    """Returns arrays ewma, cusum_pos, cusum_neg and the alarm flag per point."""
    e, sp, sn = 0.0, 0.0, 0.0
    limit = L * np.sqrt(lam / (2 - lam))
    out = []
    for x in z:
        e = lam * x + (1 - lam) * e
        sp = max(0.0, sp + x - k)
        sn = max(0.0, sn - x - k)
        out.append((e, sp, sn, abs(e) > limit or sp > h or sn > h))
    return np.array(out, dtype=object) if out else np.empty((0, 4))


def chart(series, center, sigma, cfg, recent_from):
    """series: DataFrame with date and value, sorted. Returns a summary dict or None."""
    f = cfg["flags"]
    z = ((series["value"] - center) / sigma).values
    res = ewma_cusum(z, f["ewma_lambda"], f["ewma_L"], f["cusum_k"], f["cusum_h"])
    recent = series["date"].values >= recent_from
    alarms = [i for i in range(len(series)) if res[i][3] and recent[i]]
    if not alarms:
        return None
    i = alarms[-1]
    direction = "up" if res[i][0] > 0 or res[i][1] > res[i][2] else "down"
    return {"first_alarm": series["date"].iloc[alarms[0]], "last_date": series["date"].iloc[-1],
            "ewma": round(float(res[-1][0]), 2), "cusum_pos": round(float(res[-1][1]), 2),
            "cusum_neg": round(float(res[-1][2]), 2), "direction": direction, "n_points": len(series)}


def demand_flags(preds, cfg):
    """preds: backtest predictions of the shipped demand model."""
    f = cfg["flags"]
    if preds.empty:
        return []
    p = preds.assign(value=preds["actual_per_head"] - preds["pred_per_head"]).sort_values("date")
    recent_from = (pd.Timestamp(p["date"].max()) - pd.Timedelta(days=f["recent_days"])).strftime("%Y-%m-%d")
    global_sigma = spread(p["value"])
    rows = []
    for (dish, meal), g in p.groupby(["dish", "meal"]):
        phase1 = g[g["date"] < recent_from]["value"]
        if len(phase1) < f["min_points"] or (g["date"] >= recent_from).sum() == 0:
            continue
        sigma = max(spread(phase1), 0.5 * global_sigma)
        r = chart(g[["date", "value"]], float(phase1.mean()), sigma, cfg, recent_from)
        if r:
            word = "taken more than forecast" if r["direction"] == "up" else "taken less than forecast"
            rows.append({"dish": dish, "meal": meal, "flag": f"demand_{r['direction']}",
                         "detail": f"{word} (EWMA/CUSUM on forecast errors since {r['first_alarm']})", **r})
    return rows


def leftover_flags(prod, cfg):
    f = cfg["flags"]
    p = prod[prod["leftover_frac"].notna() & ~prod["bad_row"]].sort_values("date")
    if p.empty:
        return []
    recent_from = (pd.Timestamp(p["date"].max()) - pd.Timedelta(days=f["recent_days"])).strftime("%Y-%m-%d")
    rows = []
    for (dish, meal), g in p.groupby(["dish", "meal"]):
        phase1 = g[g["date"] < recent_from]["leftover_frac"]
        if len(phase1) < f["min_points"] or (g["date"] >= recent_from).sum() == 0:
            continue
        sigma = spread(phase1)
        if not sigma or np.isnan(sigma) or sigma <= 0:
            continue
        s = g[["date"]].assign(value=g["leftover_frac"].values)
        r = chart(s, float(phase1.mean()), sigma, cfg, recent_from)
        if r and r["direction"] == "up":
            rows.append({"dish": dish, "meal": meal, "flag": "leftover_up",
                         "detail": f"more left in the pot than usual since {r['first_alarm']} "
                                   f"(usual {phase1.mean():.0%} of cooked)", **r})
    return rows


def bin_flags(rates):
    rows = []
    if rates.empty:
        return rows
    ok = rates[~rates["low_data"] & (rates["inseparable_group"] == "")]
    med = ok.groupby("category")["bin_rate"].median()
    for r in ok.itertuples():
        m = med.get(r.category, np.nan)
        if pd.notna(m) and m > 0 and r.bin_rate > 1.5 * m and r.bin_rate > r.overall_rate:
            rows.append({"dish": r.dish, "meal": "", "flag": "high_bin_rate",
                         "detail": f"about {r.bin_rate:.0%} of what is served ends up in the bin "
                                   f"(other {r.category} dishes: {m:.0%}). Register-only estimate."})
    for g in sorted(set(rates.loc[rates["inseparable_group"] != "", "inseparable_group"])):
        rows.append({"dish": g, "meal": "", "flag": "inseparable",
                     "detail": "always served together, so the register can't split their bin waste. Vision can."})
    return rows


def vision_flags(vis, cfg):
    """Dishes students take but leave: high leftover level, or leftovers on most plates."""
    if vis.empty:
        return []
    f = cfg["flags"]
    recent_from = (pd.Timestamp(vis["date"].max()) - pd.Timedelta(days=f["recent_days"])).strftime("%Y-%m-%d")
    v = vis[vis["date"] >= recent_from]
    rows = []
    for (dishes, meal), g in v.groupby(["dishes", "meal"]):
        if len(g) < 3:
            continue
        lvl = g["mean_leftover_level"].mean()
        often = g["plates_with_leftover"].mean()
        if pd.notna(lvl) and lvl >= 2:
            detail = f"after-photos show a lot left on plates (mean level {lvl:.1f} of 3)"
        elif pd.isna(lvl) and often >= f["taken_not_eaten_share"]:
            detail = f"leftovers on {often:.0%} of photographed plates (leftover level not set up yet)"
        else:
            continue
        rows.append({"dish": dishes, "meal": meal, "flag": "taken_not_eaten", "detail": detail})
    return rows


def all_flags(preds, prod, rates, vis, cfg, synthetic):
    rows = demand_flags(preds, cfg) + leftover_flags(prod, cfg) + bin_flags(rates) + vision_flags(vis, cfg)
    cols = ["dish", "meal", "flag", "detail", "first_alarm", "last_date", "ewma", "cusum_pos",
            "cusum_neg", "n_points"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df["is_synthetic"] = synthetic
    return df
