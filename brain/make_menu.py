"""Draft next month's menu from the history.

    python make_menu.py --data data/real --month 2026-11

1. Learn the menu shape from the last menu.slot_history_days: for each meal and weekday, how
   many dishes of each category (one dal, one sabzi, one rice ...). Dishes served at nearly every
   meal (menu.staple_share, e.g. chapati, tea) are staples and are always kept.
2. Score every dish that has been served at that meal:
       waste per head  = leftover per head + bin rate x served per head
       demand per head = served per head
   Both are compared inside the category (z-scores), so a dal competes with other dals.
   cost = z(waste) - demand_weight * z(demand) + reject_penalty * times staff removed it
   Dishes served fewer than 3 times are pulled towards their category average.
3. Pick dishes for every slot with PuLP to get the lowest total cost, with one rule: a dish is
   served at most menu.max_in_window times in any menu.repeat_window_days days at the same meal. A category with
   fewer dishes than that (2 egg dishes for a daily egg slot, say) gets a shorter window, and
   the report lists those categories.

The output is a draft. Staff edit it in the app, and their edits are saved as feedback.
The waste numbers in the summary are model estimates, not measurements.
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

import feedback
from clean_data import load_and_clean
from utils import banner, load_config, out_dir

SHRINK = 3   # dishes with few servings are pulled towards the category average


def slot_pattern(prod, cfg, end_date):
    m = cfg["menu"]
    start = (pd.Timestamp(end_date) - pd.Timedelta(days=m["slot_history_days"])).strftime("%Y-%m-%d")
    h = prod[(prod["date"] >= start) & (prod["date"] <= end_date)]
    staples = {}
    for meal, g in h.groupby("meal"):
        n = g["date"].nunique()
        share = g.groupby("dish")["date"].nunique() / n
        staples[meal] = sorted(share[share >= m["staple_share"]].index)
    pattern = {}
    for (meal, wd), g in h.groupby(["meal", "weekday"]):
        rest = g[~g["dish"].isin(staples.get(meal, []))]
        per_day = [Counter(x["category"]) for _, x in rest.groupby("date")]
        cats = set().union(*per_day) if per_day else set()
        counts = {c: int(round(np.median([d.get(c, 0) for d in per_day]))) for c in cats}
        pattern[(meal, wd)] = {c: k for c, k in counts.items() if k > 0}
    return pattern, staples


def dish_scores(prod, rates, edits, cfg):
    m = cfg["menu"]
    p = prod[prod["usable"]].copy()
    p["leftover_ph"] = p["leftover_kg"] / p["headcount"]
    rate = rates.set_index("dish")["bin_rate"] if not rates.empty else pd.Series(dtype=float)
    overall = float(rates["overall_rate"].iloc[0]) if not rates.empty else 0.0
    g = p.groupby(["dish", "meal", "category"]).agg(served_ph=("served_per_head", "mean"),
                                                    leftover_ph=("leftover_ph", "mean"),
                                                    n=("served_per_head", "size")).reset_index()
    on_thali = p.groupby("dish")["on_thali"].first()
    g["bin_rate"] = [rate.get(d, overall) if on_thali.get(d, True) else 0.0 for d in g["dish"]]
    g["bin_ph"] = g["bin_rate"] * g["served_ph"]
    g["waste_ph"] = g["leftover_ph"] + g["bin_ph"]
    for col in ["served_ph", "waste_ph"]:
        cat_mean = g.groupby(["meal", "category"])[col].transform("mean")
        g[col] = (g["n"] * g[col] + SHRINK * cat_mean) / (g["n"] + SHRINK)
    rej = feedback.rejections(edits)
    g["rejections"] = [rej.get((d, meal), 0) for d, meal in zip(g["dish"], g["meal"])]

    def z(s):
        sd = s.std()
        return (s - s.mean()) / sd if sd and sd > 0 else s * 0

    g["z_waste"] = g.groupby(["meal", "category"])["waste_ph"].transform(z)
    g["z_demand"] = g.groupby(["meal", "category"])["served_ph"].transform(z)
    g["cost"] = g["z_waste"] - m["demand_weight"] * g["z_demand"] + m["reject_penalty"] * g["rejections"]
    return g


def dish_windows(slots, window):
    """Repeat window per dish and meal: shorter when the category has too few dishes for every day."""
    out, short = {}, set()
    for date, meal, cat, count, cands in slots:
        w = max(1, min(window, len(cands) // max(count, 1)))
        if w < window:
            short.add(f"{meal} {cat} ({len(cands)} dishes, window {w})")
        for d in cands:
            out[(d, meal)] = min(out.get((d, meal), window), w)
    return out, sorted(short)


def solve(slots, cost, windows, max_in, before):
    """slots: list of (date, meal, category, count, candidates). Returns {(date, meal, category): [dishes]}."""
    import pulp
    prob = pulp.LpProblem("menu", pulp.LpMinimize)
    x = {}
    for date, meal, cat, count, cands in slots:
        for d in cands:
            x[(d, date, meal)] = pulp.LpVariable(f"x{len(x)}", cat="Binary")
    prob += pulp.lpSum(cost[(d, meal)] * v for (d, date, meal), v in x.items())
    for date, meal, cat, count, cands in slots:
        prob += pulp.lpSum(x[(d, date, meal)] for d in cands) == min(count, len(cands))
    dates = sorted({s[0] for s in slots})
    by_dish = {}
    for (d, date, meal), v in x.items():
        by_dish.setdefault((d, meal), []).append((date, v))
    first = pd.Timestamp(dates[0])
    for key, items in by_dish.items():
        window = windows[key]
        # windows that start in the last days of the previous month, then the ones in this month
        starts = [first - pd.Timedelta(days=k) for k in range(window - 1, 0, -1)] + [pd.Timestamp(x) for x in dates]
        for start in starts:
            stop = start + pd.Timedelta(days=window - 1)
            inside = [v for date, v in items if start <= pd.Timestamp(date) <= stop]
            prev = sum(1 for b in before.get(key, []) if start <= pd.Timestamp(b) < first)
            if inside and len(inside) + prev > max_in:
                prob += pulp.lpSum(inside) <= max(max_in - prev, 0)
    solver = pick_solver(pulp)
    if solver is None:
        return None, "no solver"
    prob.solve(solver)
    if pulp.LpStatus[prob.status] != "Optimal":
        return None, pulp.LpStatus[prob.status]
    out = {}
    for date, meal, cat, count, cands in slots:
        out[(date, meal, cat)] = [d for d in cands if x[(d, date, meal)].value() > 0.5]
    return out, "Optimal"


def pick_solver(pulp):
    for make in (lambda: pulp.HiGHS(msg=False), lambda: pulp.PULP_CBC_CMD(msg=False)):
        try:
            s = make()
            if s.available():
                return s
        except Exception:
            continue
    return None


def greedy(slots, cost, windows, max_in, before):
    """Used only if no LP solver is installed: fills day by day with the cheapest allowed dish."""
    used = {k: list(v) for k, v in before.items()}
    out = {}
    for date, meal, cat, count, cands in sorted(slots):
        ranked = sorted(cands, key=lambda d: cost[(d, meal)])
        pick = []
        for d in ranked:
            recent = [u for u in used.get((d, meal), []) if 0 <= (pd.Timestamp(date) - pd.Timestamp(u)).days < windows[(d, meal)]]
            if len(recent) < max_in and len(pick) < count:
                pick.append(d)
        for d in ranked:
            if len(pick) < min(count, len(cands)) and d not in pick:
                pick.append(d)
        for d in pick:
            used.setdefault((d, meal), []).append(date)
        out[(date, meal, cat)] = pick
    return out


def make_draft(data_dir, month, d=None, cfg=None):
    cfg = cfg or load_config()
    d = d or load_and_clean(data_dir, cfg)
    syn = d["synthetic"]
    out = out_dir(data_dir, syn)
    prod = d["production"]
    last = prod["date"].max()
    rates_file = out / "bin_rates.csv"
    rates = pd.read_csv(rates_file) if rates_file.exists() else pd.DataFrame()
    edits = feedback.read(data_dir, syn, "menu_edits.csv")
    pattern, staples = slot_pattern(prod, cfg, last)
    scores = dish_scores(prod, rates, edits, cfg)
    cost = {(r.dish, r.meal): r.cost for r in scores.itertuples()}
    cands = scores.groupby(["meal", "category"])["dish"].apply(list).to_dict()

    days = pd.period_range(month, month, freq="M")[0]
    dates = pd.date_range(days.start_time, days.end_time).strftime("%Y-%m-%d").tolist()
    slots = []
    for date in dates:
        wd = pd.Timestamp(date).day_name()
        for meal in cfg["meals"]:
            for cat, count in pattern.get((meal, wd), {}).items():
                options = [x for x in cands.get((meal, cat), []) if x not in staples.get(meal, [])]
                if options:
                    slots.append((date, meal, cat, count, options))

    if not slots:
        raise SystemExit("Not enough data for a menu draft: need cooked kg, leftover kg and headcount "
                         "for at least a few weeks in production.csv / meals.csv.")
    m = cfg["menu"]
    recent = prod[prod["date"] > (pd.Timestamp(dates[0]) - pd.Timedelta(days=m["repeat_window_days"])).strftime("%Y-%m-%d")]
    before = recent.groupby(["dish", "meal"])["date"].apply(list).to_dict()
    windows, short = dish_windows(slots, m["repeat_window_days"])
    chosen, status = solve(slots, cost, windows, m["max_in_window"], before)
    method = "pulp"
    if chosen is None:
        chosen, method = greedy(slots, cost, windows, m["max_in_window"], before), f"greedy (LP: {status})"

    sc = scores.set_index(["dish", "meal"])
    rows = []
    for date in dates:
        wd = pd.Timestamp(date).day_name()
        for meal in cfg["meals"]:
            picked = [(x, False) for x in staples.get(meal, [])]
            for (dt, ml, cat), dishes in chosen.items():
                if dt == date and ml == meal:
                    picked += [(x, True) for x in dishes]
            for dish, chosen_by_model in picked:
                r = sc.loc[(dish, meal)] if (dish, meal) in sc.index else None
                rows.append({"date": date, "weekday": wd, "meal": meal, "dish": dish,
                             "category": r["category"] if r is not None else "",
                             "staple": not chosen_by_model,
                             "served_per_head_g": round(r["served_ph"] * 1000, 1) if r is not None else np.nan,
                             "waste_per_head_g": round(r["waste_ph"] * 1000, 1) if r is not None else np.nan,
                             "cost": round(r["cost"], 3) if r is not None else np.nan,
                             "times_served_before": int(r["n"]) if r is not None else 0,
                             "staff_rejections": int(r["rejections"]) if r is not None else 0})
    draft = pd.DataFrame(rows).sort_values(["date", "meal", "staple", "category"]).reset_index(drop=True)
    draft["is_synthetic"] = syn

    summary = compare_to_last_month(draft, prod, sc, last)
    draft.to_csv(out / f"menu_draft_{month}.csv", index=False)
    summary.assign(month=month, is_synthetic=syn).to_csv(out / f"menu_summary_{month}.csv", index=False)
    text = banner(syn) + f"""# Menu draft for {month}

Solver: {method}. Repeat rule: at most {m['max_in_window']} time(s) in any {m['repeat_window_days']} days at the same meal.
Shorter window (too few dishes to fill every day): {'; '.join(short) or 'none'}.
Staples kept every day: {', '.join(f"{k}: {', '.join(v)}" for k, v in staples.items() if v) or 'none'}.

## Model-estimated waste per head (g), draft vs the last month actually served
These come from the same per-dish averages that picked the draft, so the draft is expected to look
better. Only serving it and measuring shows the real effect.

{summary.to_markdown(index=False)}
"""
    (out / f"menu_draft_{month}.md").write_text(text)
    return draft, summary


def compare_to_last_month(draft, prod, sc, last):
    lm = pd.Timestamp(last).to_period("M")
    past = prod[pd.to_datetime(prod["date"]).dt.to_period("M") == lm]
    rows = []
    for meal in sorted(draft["meal"].unique()):
        def per_meal(df):
            vals = [sc.loc[(r.dish, meal), "waste_ph"] for r in df[df["meal"] == meal].itertuples()
                    if (r.dish, meal) in sc.index]
            n = df[df["meal"] == meal]["date"].nunique()
            return 1000 * sum(vals) / n if n else np.nan
        rows.append({"meal": meal, f"last_month_{lm}": round(per_meal(past), 1),
                     "draft": round(per_meal(draft), 1)})
    return pd.DataFrame(rows)


def approve(data_dir, month, draft, edited, reason=""):
    """Save the staff's version: edits go to feedback, the menu goes into menu.csv."""
    d = load_and_clean(data_dir)
    syn = d["synthetic"]
    edits = []
    old = draft.groupby(["date", "meal"])["dish"].apply(set).to_dict()
    new = edited.groupby(["date", "meal"])["dish"].apply(set).to_dict()
    for key in sorted(set(old) | set(new)):
        gone = sorted(old.get(key, set()) - new.get(key, set()))
        added = sorted(new.get(key, set()) - old.get(key, set()))
        for i in range(max(len(gone), len(added))):
            o = gone[i] if i < len(gone) else ""
            n = added[i] if i < len(added) else ""
            action = "replace" if o and n else ("remove" if o else "add")
            edits.append({"month": month, "date": key[0], "meal": key[1], "old_dish": o, "new_dish": n,
                          "action": action, "reason": reason})
    if edits:
        feedback.add_menu_edits(data_dir, syn, edits)
    path = d["data_dir"] / "menu.csv"
    menu = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu = menu[~menu["date"].str.startswith(month)]
    add = edited[["date", "meal", "dish"]].copy()
    if "is_synthetic" in menu.columns:
        add["is_synthetic"] = syn
    pd.concat([menu, add], ignore_index=True).sort_values(["date", "meal"]).to_csv(path, index=False)
    return len(edits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--month", required=True, help="e.g. 2026-11")
    args = ap.parse_args()
    draft, summary = make_draft(args.data, args.month)
    print(summary.to_string(index=False))
    print(f"{len(draft)} rows in the draft, see outputs for menu_draft_{args.month}.csv and .md")


if __name__ == "__main__":
    main()
