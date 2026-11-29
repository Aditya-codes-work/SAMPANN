"""Menu prediction engine: forecast -> dish scores -> weekly (or monthly) menu with cook kg -> feedback.

    python menu_engine.py --data data/synthetic/SYNTHETIC_v3_seed7 --start 2026-11-30            # one week
    python menu_engine.py --data data/synthetic/SYNTHETIC_v3_seed7 --month 2026-12                # 4-5 weekly blocks
    python menu_engine.py --data ... --start 2026-11-30 --lock "2026-12-02,lunch,Rajma masala" --ban "Macaroni"

1. Forecast: headcount per meal for each day of the plan, from the same meal and weekday in recent
   weeks, moved to the right part of the year (term, summer_sem, break, exams, festivals) with
   calendar_full.csv. P50/P80/P90 come from how far actual headcounts fell from this forecast in
   the history.
2. Dish scores: for every dish and meal, waste per head (pot leftover + its share of the bin) and
   demand per head, as Bayesian estimates: each dish starts at its category's average and moves
   towards its own record as servings pile up, so a dish served twice is not trusted like one
   served forty times. Each score has a 90% band. The bin share per dish comes from
   bin_split.register_only (NNLS over meals).
3. Optimiser (PuLP): fills the category slots learnt from recent menus, minimising expected waste
   kg minus demand_weight x extra kg eaten. Hard rules: slot counts, repeat window, no dish on two
   days in a row, a protein dish at lunch and dinner, a sweet on festival days, staff locks and
   bans, an optional weekly cost cap. A rule that cannot be met is broken only through a slack
   with a large penalty, and the report lists every break, so the solver never just fails.
4. Cook plan: served P50/P80 per dish, cook_kg at menu_engine.cook_level, expected pot leftover
   and bin kg, and a split per hall when hall_meals.csv exists.
5. Feedback: staff edits (feedback.py) penalise rejected dishes; log_day() appends a day's
   register so the next plan uses it. menu_sim.py replays this loop week by week.

On SYNTHETIC folders all of this is "in the simulator". The real campus export has no dish rows,
so on real data only the forecast (waste_model.py) has a measured accuracy.
"""
import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd

import bin_split
import feedback
import lp_compat
import synth_calendar
from clean_data import load_and_clean
from utils import banner, load_config, out_dir, resolve

MEALS = ["breakfast", "lunch", "dinner"]
Z90 = 1.645


# ---------------------------------------------------------------- data
def load(data_dir, cfg=None):
    cfg = cfg or load_config()
    d = load_and_clean(data_dir, cfg)
    cal_path = resolve("data/campus/calendar_full.csv")
    cal = pd.read_csv(cal_path, keep_default_na=False) if cal_path.exists() else synth_calendar.build()
    d["calendar"] = cal
    term = dict(zip(cal["date"], cal["term"]))
    d["meals"]["term"] = d["meals"]["date"].map(term).fillna("term")
    hall_path = resolve(data_dir) / "hall_meals.csv"
    d["halls"] = pd.read_csv(hall_path) if hall_path.exists() else None
    return d


def history(d, asof, days=None):
    """Rows strictly before `asof` (and within `days` if given)."""
    lo = (pd.Timestamp(asof) - pd.Timedelta(days=days)).strftime("%Y-%m-%d") if days else "0000"
    p = d["production"]
    m = d["meals"]
    return (p[(p["date"] < asof) & (p["date"] >= lo)].copy(), m[(m["date"] < asof) & (m["date"] >= lo)].copy())


# ---------------------------------------------------------------- 1. forecast
def headcount_forecast(d, dates, cfg):
    """P50/P80/P90 headcount per date and meal from same-weekday history and the calendar."""
    meals = d["meals"][d["meals"]["headcount"].notna()].copy()
    cal = d["calendar"].set_index("date")
    asof = min(dates)
    hist = meals[meals["date"] < asof]
    hist = hist.assign(weekday=pd.to_datetime(hist["date"]).dt.day_name())
    norm_days = hist[hist["special_day"].isin(["normal", ""])]
    # level per part of the year, relative to term (learnt from all history)
    level = norm_days.groupby(["term", "meal"])["headcount"].median()
    wd_ratio = {}
    for meal, g in norm_days[norm_days["term"] == "term"].groupby("meal"):
        wd_ratio[meal] = (g.groupby("weekday")["headcount"].median() / g["headcount"].median()).to_dict()
    sp_ratio = {}
    for sp, g in hist[~hist["special_day"].isin(["normal", ""])].groupby("special_day"):
        base = g.apply(lambda r: level.get((r["term"], r["meal"]), np.nan), axis=1)
        sp_ratio[sp] = float(np.nanmedian(g["headcount"] / base)) if base.notna().any() else 1.0

    def fit(date, meal):
        state = cal.loc[date, "term"] if date in cal.index else "term"
        sp = cal.loc[date, "special_day"] if date in cal.index else ""
        recent = norm_days[(norm_days["meal"] == meal) & (norm_days["term"] == state)
                           & (norm_days["date"] >= (pd.Timestamp(date) - pd.Timedelta(days=35)).strftime("%Y-%m-%d"))]
        if len(recent) >= 5:
            base = recent["headcount"].median() / np.median([wd_ratio.get(meal, {}).get(w, 1.0)
                                                             for w in recent["weekday"]])
        elif (state, meal) in level.index:
            base = level[(state, meal)]
        else:
            base = level.get(("term", meal), np.nan)
        f = base * wd_ratio.get(meal, {}).get(pd.Timestamp(date).day_name(), 1.0)
        return f * (sp_ratio.get(sp, 1.0) if sp else 1.0)

    # error ratios on the last 120 days of history, one step ahead in the same way
    back = hist[hist["date"] >= (pd.Timestamp(asof) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")]
    back = back.sample(min(len(back), 150), random_state=0) if len(back) else back
    ratios = [r.headcount / fit(r.date, r.meal) for r in back.itertuples() if fit(r.date, r.meal) > 0]
    q = {k: float(np.quantile(ratios, k)) if len(ratios) > 10 else {0.5: 1.0, 0.8: 1.08, 0.9: 1.12}[k]
         for k in [0.5, 0.8, 0.9]}
    rows = []
    for date in dates:
        for meal in MEALS:
            f = fit(date, meal)
            rows.append({"date": date, "meal": meal, "term": cal.loc[date, "term"] if date in cal.index else "term",
                         "special_day": cal.loc[date, "special_day"] if date in cal.index else "",
                         "head_p50": f * q[0.5], "head_p80": f * q[0.8], "head_p90": f * q[0.9]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. dish scores
def dish_scores(d, asof, cfg, edits=None):
    """Posterior mean and sd of waste per head and served per head, per dish and meal."""
    e = cfg["menu_engine"]
    prod, meals = history(d, asof)
    rates, _ = bin_split.register_only(prod, meals, cfg)
    rate = rates.set_index("dish")["bin_rate"].to_dict() if len(rates) else {}
    overall = float(rates["overall_rate"].iloc[0]) if len(rates) else 0.0
    p = prod[prod["usable"]].copy()
    p["leftover_ph"] = p["leftover_kg"] / p["headcount"]
    p["bin_ph"] = [rate.get(dish, overall) * s if th else 0.0
                   for dish, s, th in zip(p["dish"], p["served_per_head"], p["on_thali"])]
    p["waste_ph"] = p["leftover_ph"] + p["bin_ph"]
    rows = []
    for (meal, cat), g in p.groupby(["meal", "category"]):
        stats = g.groupby("dish").agg(n=("waste_ph", "size"), lo=("leftover_ph", "mean"),
                                      w=("waste_ph", "mean"), w_var=("waste_ph", "var"),
                                      s=("served_per_head", "mean"), s_var=("served_per_head", "var"),
                                      last=("date", "max"))
        for col, var in [("w", "w_var"), ("s", "s_var")]:
            mu = g[col.replace("w", "waste_ph").replace("s", "served_per_head") if False else
                   ("waste_ph" if col == "w" else "served_per_head")].mean()
            within = float(np.nanmean(stats[var])) if stats[var].notna().any() else float(g[
                "waste_ph" if col == "w" else "served_per_head"].var())
            within = within if within and within > 0 else 1e-6
            between = max(float(stats[col].var()) - within / max(stats["n"].mean(), 1), within * 0.05) \
                if len(stats) > 1 else within
            prec = 1 / between + stats["n"] / within
            stats[f"{col}_post"] = (mu / between + stats["n"] * stats[col] / within) / prec
            stats[f"{col}_sd"] = np.sqrt(1 / prec)
        stats["lo"] = (stats["n"] * stats["lo"] + 3 * g["leftover_ph"].mean()) / (stats["n"] + 3)
        stats = stats.reset_index()
        stats["meal"], stats["category"] = meal, cat
        rows.append(stats)
    sc = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    sc["bin_rate"] = sc["dish"].map(rate).fillna(overall)
    rej = feedback.rejections(edits) if edits is not None else {}
    sc["rejections"] = [rej.get((dd, m), 0) for dd, m in zip(sc["dish"], sc["meal"])]
    cat_s = sc.groupby(["meal", "category"])["s_post"].transform("mean")
    sc["extra_eaten_ph"] = sc["s_post"] - cat_s
    sc = sc.rename(columns={"lo": "leftover_ph", "w_post": "waste_ph", "w_sd": "waste_ph_sd", "s_post": "served_ph",
                            "s_sd": "served_ph_sd", "n": "times_served", "last": "last_served"})
    sc["waste_g_lo90"] = 1000 * (sc["waste_ph"] - Z90 * sc["waste_ph_sd"])
    sc["waste_g_hi90"] = 1000 * (sc["waste_ph"] + Z90 * sc["waste_ph_sd"])
    keep = ["dish", "meal", "category", "times_served", "last_served", "waste_ph", "waste_ph_sd", "leftover_ph", "served_ph",
            "served_ph_sd", "extra_eaten_ph", "bin_rate", "rejections", "waste_g_lo90", "waste_g_hi90"]
    return sc[keep]


# ---------------------------------------------------------------- 3. optimiser
def slot_pattern(prod, cfg, asof):
    e = cfg["menu_engine"]
    h = prod[prod["date"] >= (pd.Timestamp(asof) - pd.Timedelta(days=e["history_days"])).strftime("%Y-%m-%d")]
    h = h[h["date"] < asof]
    staples = {}
    for meal, g in h.groupby("meal"):
        share = g.groupby("dish")["date"].nunique() / g["date"].nunique()
        staples[meal] = sorted(share[share >= cfg["menu"]["staple_share"]].index)
    pattern = {}
    for (meal, wd), g in h.groupby(["meal", "weekday"]):
        rest = g[~g["dish"].isin(staples.get(meal, []))]
        per_day = [Counter(x["category"]) for _, x in rest.groupby("date")]
        cats = set().union(*per_day) if per_day else set()
        counts = {c: int(round(np.median([dd.get(c, 0) for dd in per_day]))) for c in cats}
        pattern[(meal, wd)] = {c: k for c, k in counts.items() if k > 0}
    return pattern, staples


def plan(data_dir, start, days=7, d=None, cfg=None, locks=(), bans=(), overrides=None, write=True, tag=None):
    """Plan `days` days from `start`. locks: [(date, meal, dish)], bans: [dish]. Returns (menu, report)."""
    cfg = json.loads(json.dumps(cfg or load_config()))
    if overrides:
        cfg["menu_engine"].update(overrides)
    e = cfg["menu_engine"]
    d = d or load(data_dir, cfg)
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d").tolist()
    prod, _ = history(d, start)
    if prod.empty:
        raise SystemExit(f"No history before {start} in {data_dir}.")
    edits = feedback.read(d["data_dir"], d["synthetic"], "menu_edits.csv")
    scores = dish_scores(d, start, cfg, edits)
    fc = headcount_forecast(d, dates, cfg).set_index(["date", "meal"])
    pattern, staples = slot_pattern(prod, cfg, start)
    sc = scores.set_index(["dish", "meal"])
    cands = scores.groupby(["meal", "category"])["dish"].apply(list).to_dict()
    bans = set(bans)
    cal = d["calendar"].set_index("date")

    prot = e["protein_categories"]
    slots = []
    for date in dates:
        wd = pd.Timestamp(date).day_name()
        for meal in MEALS:
            pat = dict(pattern.get((meal, wd), {}))
            staple_prot = any(sc.loc[(x, meal), "category"] in prot for x in staples.get(meal, []) if (x, meal) in sc.index)
            if meal in e["protein_meals"] and not staple_prot and not any(c in pat for c in prot):
                best = max(prot, key=lambda c: len(cands.get((meal, c), [])))
                if cands.get((meal, best)):
                    pat[best] = 1          # the learnt pattern had no protein that day: add one
            if (meal != "breakfast" and date in cal.index and cal.loc[date, "special_day"] == "festival"
                    and "sweet" not in pat and cands.get((meal, "sweet"))):
                pat["sweet"] = 1           # festival: a sweet at lunch and dinner
            for cat, count in sorted(pat.items()):
                opts = [x for x in cands.get((meal, cat), []) if x not in staples.get(meal, []) and x not in bans]
                if opts:
                    slots.append((date, meal, cat, count, opts))
    if not slots:
        raise SystemExit("Not enough history to learn the menu slots.")

    def cost(dish, date, meal):
        r = sc.loc[(dish, meal)]
        H = fc.loc[(date, meal), "head_p50"]
        return float(H * (r["waste_ph"] - e["demand_weight"] * r["extra_eaten_ph"]) + e["reject_penalty_kg"] * r["rejections"])

    menu, status, breaks = solve(slots, cost, staples, d, start, dates, cfg, locks, sc, fc, cal)
    plan_df = cook_plan(menu, sc, fc, d, cfg)
    report = {"start": start, "days": days, "status": status, "rule_breaks": breaks,
              "staples": staples, "violations": check_rules(plan_df, cfg, d, start, cal)}
    if write:
        out = out_dir(d["data_dir"], d["synthetic"]) / "menu_engine"
        out.mkdir(parents=True, exist_ok=True)
        name = tag or f"plan_{start}_{days}d"
        plan_df.to_csv(out / f"{name}.csv", index=False)
        scores.to_csv(out / f"dish_scores_{start}.csv", index=False)
        write_report(out / f"{name}.md", plan_df, report, d["synthetic"])
    return plan_df, report


def solve(slots, cost, staples, d, start, dates, cfg, locks, sc, fc, cal):
    import pulp
    e = cfg["menu_engine"]
    prob = pulp.LpProblem("menu_week", pulp.LpMinimize)
    x, obj, breaks_vars = {}, [], []
    for date, meal, cat, count, opts in slots:
        for dish in opts:
            v = lp_compat.binary(pulp, prob, f"x{len(x)}")
            x[(dish, date, meal)] = v
            obj.append(cost(dish, date, meal) * v)
    BIG = e["slack_penalty"]

    def slack(name):
        s = lp_compat.continuous(pulp, prob, f"s{len(breaks_vars)}")
        breaks_vars.append((name, s))
        obj.append(BIG * s)
        return s

    locked = {(dt, ml): set() for dt, ml in [(dt, ml) for dt in dates for ml in MEALS]}
    for dt, ml, dish in locks:
        if dt in dates:
            locked[(dt, ml)].add(dish)
    # slot counts (a locked dish fills its own category's slot)
    for date, meal, cat, count, opts in slots:
        n = min(count, len(opts))
        under, over = slack(f"slot {date} {meal} {cat}: fewer dishes"), slack(f"slot {date} {meal} {cat}: more dishes")
        prob += pulp.lpSum(x[(dd, date, meal)] for dd in opts) + under - over == n
    for (dt, ml), dishes in locked.items():
        for dish in dishes:
            if (dish, dt, ml) in x:
                prob += x[(dish, dt, ml)] == 1
    # repeat window per meal (shorter when a category has too few dishes, like make_menu)
    window, max_in = e["repeat_window_days"], e["max_in_window"]
    prod = d["production"]
    before = prod[(prod["date"] < start) & (prod["date"] >= (pd.Timestamp(start) - pd.Timedelta(days=window)).strftime("%Y-%m-%d"))]
    seen_before = before.groupby(["dish", "meal"])["date"].apply(set).to_dict()
    seen_day = before.groupby("dish")["date"].apply(set).to_dict()
    n_opts = {}
    for date, meal, cat, count, opts in slots:
        for dish in opts:
            n_opts[(dish, meal)] = min(n_opts.get((dish, meal), 99), len(opts) // max(count, 1))
    by_dm = {}
    for (dish, date, meal), v in x.items():
        by_dm.setdefault((dish, meal), []).append((date, v))
    short = set()
    eff = effective_windows(d, start, cfg)
    for (dish, meal), items in by_dm.items():
        w = max(1, min(eff.get((meal, sc.loc[(dish, meal), "category"]), window), n_opts[(dish, meal)]))
        if w < window:
            short.add(f"{meal} {sc.loc[(dish, meal), 'category']}")
        for k in range(-(w - 1), len(dates)):
            lo = pd.Timestamp(dates[0]) + pd.Timedelta(days=k)
            hi = lo + pd.Timedelta(days=w - 1)
            inside = [v for dt, v in items if lo <= pd.Timestamp(dt) <= hi]
            prev = sum(1 for b in seen_before.get((dish, meal), set()) if lo <= pd.Timestamp(b) <= hi)
            if inside and len(inside) + prev > max_in:
                prob += pulp.lpSum(inside) <= max(max_in - prev, 0)
    # no dish on two days in a row (any meal), for dishes whose category has room for it
    exempt = set()
    if e["no_consecutive_days"]:
        by_dish = {}
        for (dish, date, meal), v in x.items():
            if eff.get((meal, sc.loc[(dish, meal), "category"]), window) < 2:
                exempt.add(dish)           # category too small at this meal for a gap day
                continue
            by_dish.setdefault(dish, {}).setdefault(date, []).append(v)
        for dish, per_day in by_dish.items():
            prev_day = (pd.Timestamp(dates[0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if prev_day in seen_day.get(dish, set()):
                prob += pulp.lpSum(per_day.get(dates[0], [])) <= 0
            for a, b in zip(dates[:-1], dates[1:]):
                vs = per_day.get(a, []) + per_day.get(b, [])
                if len(vs) > 1:
                    prob += pulp.lpSum(vs) <= 1
    # protein at lunch and dinner
    prot = set(e["protein_categories"])
    for date in dates:
        for meal in e["protein_meals"]:
            fixed = sum(1 for s in staples.get(meal, []) if (s, meal) in sc.index and sc.loc[(s, meal), "category"] in prot)
            vs = [v for (dish, dt, ml), v in x.items() if dt == date and ml == meal and sc.loc[(dish, ml), "category"] in prot]
            if fixed == 0 and vs:
                prob += pulp.lpSum(vs) + slack(f"protein {date} {meal}") >= 1
    # a sweet on festival days (lunch and dinner)
    for date in dates:
        if date in cal.index and cal.loc[date, "special_day"] == "festival":
            for meal in ["lunch", "dinner"]:
                vs = [v for (dish, dt, ml), v in x.items() if dt == date and ml == meal and sc.loc[(dish, ml), "category"] == "sweet"]
                if vs:
                    prob += pulp.lpSum(vs) + slack(f"festival sweet {date} {meal}") >= 1
    # optional weekly cost cap
    cap = e.get("weekly_cost_cap_inr")
    if cap:
        price = e["cost_per_kg"]
        spend = pulp.lpSum(price.get(sc.loc[(dish, ml), "category"], price["unknown"]) * fc.loc[(dt, ml), "head_p80"]
                           * sc.loc[(dish, ml), "served_ph"] * v for (dish, dt, ml), v in x.items())
        prob += spend <= cap * len(dates) / 7 + slack("weekly cost cap (INR)")
    prob += pulp.lpSum(obj)
    solver = lp_compat.solver(pulp, e["time_limit_s"])
    if solver is None:
        raise SystemExit("No LP solver found. Install pulp<3 (comes with CBC): pip install 'pulp>=2.8,<3'")
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    chosen = {}
    for (dish, date, meal), v in x.items():
        if (v.value() or 0) > 0.5:
            chosen.setdefault((date, meal), []).append(dish)
    for (dt, ml), dishes in locked.items():
        for dish in dishes:
            if dish not in chosen.get((dt, ml), []):
                chosen.setdefault((dt, ml), []).append(dish)       # locked dish outside the learnt slots
    breaks = [{"rule": name, "amount": round(float(s.value() or 0), 2)} for name, s in breaks_vars if (s.value() or 0) > 1e-6]
    notes = []
    if short:
        notes.append("shorter repeat window (too few dishes): " + "; ".join(sorted(short)))
    if exempt:
        notes.append(f"{len(exempt)} dishes exempt from the consecutive-day rule (category too small)")
    menu = []
    for date in dates:
        for meal in MEALS:
            for s in staples.get(meal, []):
                menu.append((date, meal, s, True))
            for dish in chosen.get((date, meal), []):
                menu.append((date, meal, dish, False))
    return menu, status + ("; " + " | ".join(notes) if notes else ""), breaks


# ---------------------------------------------------------------- 4. cook plan
def cook_plan(menu, sc, fc, d, cfg):
    """cook_kg = expected served (P50 headcount) + the dish's usual pot leftover per head, i.e. what
    the kitchen's own record says it needs. served_p80/p90 are the lines to keep extra ready for.
    (The real export shows pot leftovers of only ~30-40 kg a meal campus-wide, so cooking every dish
    to P80 would add waste; the menu choice and the bin are the bigger levers.)"""
    rows = []
    for date, meal, dish, staple in menu:
        f = fc.loc[(date, meal)]
        r = sc.loc[(dish, meal)] if (dish, meal) in sc.index else None
        if r is None:
            rows.append({"date": date, "meal": meal, "dish": dish, "staple": staple, "category": "unknown"})
            continue
        s50 = f["head_p50"] * r["served_ph"]
        cv_d = r["served_ph_sd"] / max(r["served_ph"], 1e-9)
        k80 = np.exp(0.8416 * cv_d) * f["head_p80"] / f["head_p50"]
        k90 = np.exp(1.2816 * cv_d) * f["head_p90"] / f["head_p50"]
        lo = f["head_p50"] * r["leftover_ph"]
        bin_kg = r["bin_rate"] * s50 if r["category"] not in cfg["not_on_thali"] else 0.0
        rows.append({"date": date, "weekday": pd.Timestamp(date).day_name(), "meal": meal, "dish": dish,
                     "category": r["category"], "staple": staple,
                     "headcount_p50": round(f["head_p50"]), "served_p50_kg": round(s50, 1),
                     "served_p80_kg": round(s50 * k80, 1), "served_p90_kg": round(s50 * k90, 1),
                     "cook_kg": round(s50 + lo, 1), "expected_pot_leftover_kg": round(lo, 1),
                     "expected_bin_kg": round(bin_kg, 1), "expected_waste_kg": round(lo + bin_kg, 1),
                     "waste_g_per_head": round(1000 * r["waste_ph"], 2),
                     "waste_g_band90": f"{max(r['waste_g_lo90'], 0):.2f}-{r['waste_g_hi90']:.2f}",
                     "times_served_before": int(r["times_served"]), "term": f["term"], "special_day": f["special_day"]})
    out = pd.DataFrame(rows)
    halls = d.get("halls")
    if halls is not None and len(halls):
        recent = halls[halls["date"] >= (pd.Timestamp(out["date"].min()) - pd.Timedelta(days=28)).strftime("%Y-%m-%d")]
        recent = recent[recent["date"] < out["date"].min()]
        share = recent.groupby("hall")["headcount"].sum()
        share = (share / share.sum()).round(4)
        for h, s in share.items():
            out[f"cook_kg_{h}"] = (out["cook_kg"] * s).round(1)
    out["is_synthetic"] = d["synthetic"]
    return out


# ---------------------------------------------------------------- rule checks (also used on Gemini menus)
def effective_windows(d, start, cfg):
    """Repeat window per (meal, category): the configured window, shorter only when the category has
    too few dishes to fill every day (e.g. 3 egg dishes for a daily egg slot -> window 3)."""
    e = cfg["menu_engine"]
    prod, _ = history(d, start, e["history_days"])
    out = {}
    for (meal, cat), g in prod.groupby(["meal", "category"]):
        per_day = g.groupby("date")["dish"].nunique().median()
        out[(meal, cat)] = int(max(1, min(e["repeat_window_days"], g["dish"].nunique() // max(per_day, 1))))
    return out


def check_rules(menu, cfg, d, start, cal=None, allowed=None):
    """Counts rule violations in any menu (columns date, meal, dish). Same checks for every method."""
    e = cfg["menu_engine"]
    info = d["dish_info"].set_index("dish")["category"].to_dict()
    allowed = set(allowed) if allowed is not None else set(d["production"]["dish"])
    cal = cal if cal is not None else d["calendar"].set_index("date")
    m = menu[["date", "meal", "dish"]].copy()
    m["category"] = m["dish"].map(info).fillna("unknown")
    staples = set(menu.loc[menu.get("staple", pd.Series(False, index=menu.index)).astype(bool), "dish"]) \
        if "staple" in menu.columns else set()
    out = Counter()
    out["not_on_allowed_list"] = int((~m["dish"].isin(allowed)).sum())
    out["same_dish_twice_in_meal"] = int(m.duplicated(["date", "meal", "dish"]).sum())
    for (date, meal), g in m.groupby(["date", "meal"]):
        if meal in e["protein_meals"] and not g["category"].isin(e["protein_categories"]).any():
            out["no_protein"] += 1
        if date in cal.index and cal.loc[date, "special_day"] == "festival" and meal != "breakfast" \
                and not (g["category"] == "sweet").any():
            out["festival_without_sweet"] += 1
    nm = m[~m["dish"].isin(staples)]
    small = {k for k, w in effective_windows(d, start, cfg).items() if w < 2}
    keep = [(ml, c) not in small for ml, c in zip(nm["meal"], nm["category"])]
    days = nm[keep].groupby("dish")["date"].apply(lambda s: sorted(set(s)))
    for dish, ds in days.items():
        ts = pd.to_datetime(pd.Series(ds))
        out["dish_on_consecutive_days"] += int((ts.diff().dt.days == 1).sum())
    windows = effective_windows(d, start, cfg)
    for (dish, meal), g in nm.groupby(["dish", "meal"]):
        ts = pd.to_datetime(pd.Series(sorted(set(g["date"]))))
        w = windows.get((meal, g["category"].iloc[0]), e["repeat_window_days"])
        out["repeat_window"] += int((ts.diff().dt.days < w).sum())
    return dict(out)


# ---------------------------------------------------------------- 5. feedback loop
def log_day(data_dir, meals_rows, prod_rows):
    """Append one day's register (lists of dicts in the template columns) to the data folder."""
    folder = resolve(data_dir)
    for name, rows in [("meals.csv", meals_rows), ("production.csv", prod_rows)]:
        if not rows:
            continue
        path = folder / name
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = pd.DataFrame(rows).astype(str)
        keys = ["date", "meal"] + (["dish"] if name == "production.csv" else [])
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(keys, keep="last")
        merged.reindex(columns=list(dict.fromkeys(list(old.columns) + list(new.columns)))).sort_values(keys).to_csv(path, index=False)


def plan_month(data_dir, month, d=None, cfg=None, **kw):
    """Four or five weekly blocks: week 1 is firm, the rest are drafts that are re-planned every
    Sunday with the new week's records (menu_sim.replay shows that loop)."""
    first = pd.Period(month, "M").start_time
    last = pd.Period(month, "M").end_time.normalize()
    start = first - pd.Timedelta(days=first.weekday())        # the Monday on or before the 1st
    d = d or load(data_dir, cfg)
    blocks, reports = [], []
    s = start
    while s <= last:
        menu, rep = plan(data_dir, s.strftime("%Y-%m-%d"), 7, d=d, cfg=cfg, write=False, **kw)
        menu["block"] = "firm" if s == start else "draft"
        blocks.append(menu)
        reports.append(rep)
        # the next block plans as if this one had been served: append its menu as history
        d = with_planned_history(d, menu)
        s += pd.Timedelta(days=7)
    out = pd.concat(blocks, ignore_index=True)
    out = out[(out["date"] >= first.strftime("%Y-%m-%d")) & (out["date"] <= last.strftime("%Y-%m-%d"))]
    folder = out_dir(d["data_dir"], d["synthetic"]) / "menu_engine"
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / f"plan_month_{month}.csv", index=False)
    return out, reports


def with_planned_history(d, menu):
    """Copy of d where the planned dishes are in production with their expected kg, so the repeat
    and consecutive-day rules carry over into the next block."""
    d = dict(d)
    add = menu[["date", "meal", "weekday", "dish", "category"]].copy()
    vc = d["production"].groupby("dish")["vision_class"].first()
    add["vision_class"] = add["dish"].map(vc).fillna("other")
    add["on_thali"] = add["vision_class"] != ""
    add["cooked_kg"], add["leftover_kg"] = menu["cook_kg"], menu["expected_pot_leftover_kg"]
    add["served_kg"], add["headcount"] = menu["served_p50_kg"], menu["headcount_p50"]
    add["served_per_head"] = add["served_kg"] / add["headcount"]
    add["usable"], add["bad_row"], add["is_outlier"], add["ran_out"] = False, False, False, False
    d["production"] = pd.concat([d["production"], add], ignore_index=True)
    return d


def write_report(path, plan_df, report, synthetic):
    by_meal = plan_df.groupby("meal")[["cook_kg", "expected_pot_leftover_kg", "expected_bin_kg", "expected_waste_kg"]].sum().round(0)
    grid = plan_df.groupby(["date", "meal"])["dish"].apply(lambda s: ", ".join(s)).unstack()[MEALS]
    text = banner(synthetic) + f"""# Menu plan from {report['start']} ({report['days']} days)

Solver: {report['status']}
Rule breaks forced by the data: {len(report['rule_breaks'])}{' - ' + '; '.join(b['rule'] for b in report['rule_breaks']) if report['rule_breaks'] else ''}
Rule check on the final menu: {report['violations'] or 'no violations'}

## Menu
{grid.to_markdown()}

## Totals (kg)
{by_meal.to_markdown()}

Cook kg = expected served at the P50 headcount + the dish's usual pot leftover. Keep extra ready up to served_p80_kg.
{"In the simulator: these are model estimates on SYNTHETIC data." if synthetic else ""}
"""
    path.write_text(text)


def parse_lock(s):
    date, meal, dish = [x.strip() for x in s.split(",", 2)]
    return date, meal, dish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/SYNTHETIC_v3_seed7")
    ap.add_argument("--start", help="first day of a weekly plan, e.g. 2026-11-30")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--month", help="e.g. 2026-12")
    ap.add_argument("--lock", action="append", default=[], help='"date,meal,dish"')
    ap.add_argument("--ban", action="append", default=[])
    args = ap.parse_args()
    locks = [parse_lock(x) for x in args.lock]
    if args.month:
        out, reps = plan_month(args.data, args.month, locks=locks, bans=args.ban)
        print(out.groupby(["block"])["date"].agg(["min", "max", "nunique"]))
    else:
        menu, rep = plan(args.data, args.start, args.days, locks=locks, bans=args.ban)
        print(rep["status"], "| breaks:", rep["rule_breaks"], "| violations:", rep["violations"])
        print(menu.groupby(["date", "meal"])["dish"].apply(", ".join).unstack().to_string())


if __name__ == "__main__":
    main()
