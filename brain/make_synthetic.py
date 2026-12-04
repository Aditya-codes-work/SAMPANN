"""Make SYNTHETIC history in the template format, only for testing the code.

    python make_synthetic.py

Writes data/synthetic/SYNTHETIC_six_months/ (meals, production, menu, plate_signal) and
TRUTH_*.csv files with the true numbers the generator used. Every row has is_synthetic = true.
Never copy these rows into data/real/: that would inflate every result.

Everything below is an assumption: base portions, bin rates, headcounts, the June/July
vacation dip, special days. Dishes and the weekly menu shape come from the real 1-15 Oct menu.
Planted on purpose, so tests can check we find them:
    - three dishes with a high bin rate (config: synthetic.planted_high_bin)
    - one dish whose demand drops 35% in the last month (synthetic.planted_drop_dish)
Also a few messy rows (spellings, 'Nil', grams, grouped leftovers, missing days) to test cleaning.
"""
import argparse

import numpy as np
import pandas as pd

from utils import load_config, norm, resolve

SERVED_PER_HEAD = {"rice": 0.13, "flatbread": 0.10, "bread_slice": 0.05, "dal_legume": 0.11,
                   "sabzi": 0.10, "curd": 0.06, "grain_dish": 0.12, "egg_boiled": 0.05,
                   "egg_cooked": 0.05, "fried_snack": 0.04, "sweet": 0.06, "salad": 0.03,
                   "fruit": 0.07, "drink": 0.18, "unknown": 0.08}
BIN_RATE = {"rice": 0.12, "flatbread": 0.08, "bread_slice": 0.10, "dal_legume": 0.10, "sabzi": 0.12,
            "curd": 0.08, "grain_dish": 0.10, "egg_boiled": 0.06, "egg_cooked": 0.08,
            "fried_snack": 0.15, "sweet": 0.05, "salad": 0.25, "fruit": 0.05, "drink": 0.0,
            "unknown": 0.10}
MONTH_FACTOR = {6: 0.6, 7: 0.85}          # summer vacation (assumed)
SWAP_CATEGORIES = {"sabzi", "dal_legume", "rice", "grain_dish", "sweet", "salad", "fried_snack", "curd"}


def weekly_template(menu, info):
    """weekday -> meal -> list of dishes, from the real dated menu (first 7 days)."""
    cat = dict(zip(info["dish"].map(norm), info["category"]))
    menu = menu.copy()
    menu["weekday"] = pd.to_datetime(menu["date"]).dt.day_name()
    first = sorted(menu["date"].unique())[:7]
    menu = menu[menu["date"].isin(first)]
    menu = menu[menu["dish"].map(lambda d: cat.get(norm(d), "unknown")) != "condiment"]
    tpl = {}
    for (wd, meal), g in menu.groupby(["weekday", "meal"]):
        tpl.setdefault(wd, {})[meal] = list(dict.fromkeys(g["dish"]))
    for wd in tpl:
        tpl[wd]["breakfast"] = tpl[wd].get("breakfast", []) + ["Tea", "Hot milk"]
    return tpl


def month_menus(tpl, cat, months, rng, keep):
    """Each month starts from the weekly template and swaps about a third of the dishes.

    Dishes in `keep` (the planted ones) are never swapped out, so they are served every month.
    """
    pool = {}
    for wd in tpl:
        for meal, dishes in tpl[wd].items():
            for d in dishes:
                pool.setdefault((meal, cat[norm(d)]), set()).add(d)
    out = []
    for _ in range(months):
        m = {}
        for wd in tpl:
            m[wd] = {}
            for meal, dishes in tpl[wd].items():
                new = []
                for d in dishes:
                    c = cat[norm(d)]
                    options = sorted(pool[(meal, c)] - set(dishes))
                    if c in SWAP_CATEGORIES and options and d not in keep and rng.random() < 0.35:
                        d = options[rng.integers(len(options))]
                    new.append(d)
                m[wd][meal] = list(dict.fromkeys(new))
        out.append(m)
    return out


def special_calendar(days, rng):
    special = {}
    for d in pd.date_range("2026-05-04", "2026-05-10").append(pd.date_range("2026-09-21", "2026-09-27")):
        special[d.strftime("%Y-%m-%d")] = "exam"
    choices = rng.choice(len(days), size=8, replace=False)
    for i in choices[:6]:
        special[days[i]] = "holiday"
    for i in choices[6:]:
        special[days[i]] = "festival"
    return special


def generate(cfg=None, months=None, seed=None):
    cfg = cfg or load_config()
    s = cfg["synthetic"]
    months = months or s["months"]
    rng = np.random.default_rng(s["seed"] if seed is None else seed)
    info = pd.read_csv(resolve("mappings/dish_info.csv"), dtype=str, keep_default_na=False)
    cat = dict(zip(info["dish"].map(norm), info["category"]))
    cat.update({"tea": "drink", "hot milk": "drink"})
    tpl = weekly_template(pd.read_csv(resolve("data/real/menu.csv")), info)

    start = pd.Timestamp(s["start"])
    end = start + pd.DateOffset(months=months)
    days = pd.date_range(start, end - pd.Timedelta(days=1)).strftime("%Y-%m-%d").tolist()
    plan_days = pd.date_range(end, end + pd.Timedelta(days=6)).strftime("%Y-%m-%d").tolist()
    keep = set(s["planted_high_bin"]) | {s["planted_drop_dish"]}
    menus = month_menus(tpl, cat, months + 1, rng, keep)
    special = special_calendar(days, rng)
    last_month = pd.Timestamp(days[-1]).to_period("M")
    photo_from = (end - pd.DateOffset(months=s["photo_months"])).strftime("%Y-%m-%d")

    all_dishes = sorted({d for m in menus for wd in m for meal in m[wd] for d in m[wd][meal]})
    popularity = {d: float(np.exp(rng.normal(0, 0.2))) for d in all_dishes}
    planted_bin = {norm(d) for d in s["planted_high_bin"]}
    bin_rate = {}
    for d in all_dishes:
        r = BIN_RATE[cat[norm(d)]] * rng.uniform(0.8, 1.2)
        bin_rate[d] = 0.40 if norm(d) in planted_bin else r
    drop_dish = s["planted_drop_dish"]
    skip = set(rng.choice(days[10:], size=3, replace=False))   # days with nothing entered

    meals, prod, menu_rows, signal, truth = [], [], [], [], []
    for day in days + plan_days:
        ts = pd.Timestamp(day)
        mi = (ts.year - start.year) * 12 + ts.month - start.month
        wd = ts.day_name()
        for meal in cfg["meals"]:
            dishes = menus[mi][wd].get(meal, [])
            for d in dishes:
                menu_rows.append({"date": day, "meal": meal, "dish": d, "is_synthetic": True})
            if day in plan_days or day in skip:
                continue
            sp = special.get(day, "")
            head = s["base_headcount"][meal] * MONTH_FACTOR.get(ts.month, 1.0)
            head *= {"Sunday": {"breakfast": 0.75, "dinner": 0.9}, "Saturday": {"dinner": 0.88}}.get(wd, {}).get(meal, 1.0)
            head *= {"holiday": 0.55, "exam": 1.05, "festival": 1.08}.get(sp, 1.0)
            head = int(round(head * (1 + rng.normal(0, 0.04))))

            strong_sabzi = any(cat[norm(d)] == "sabzi" and popularity[d] > 1.15 for d in dishes)
            bin_total = 0.0
            for d in dishes:
                c = cat[norm(d)]
                ph = SERVED_PER_HEAD[c] * popularity[d]
                if d == drop_dish and ts.to_period("M") == last_month:
                    ph *= 0.65
                if strong_sabzi and c == "dal_legume":
                    ph *= 0.9
                if strong_sabzi and c == "rice":
                    ph *= 1.05
                if sum(cat[norm(x)] == c for x in dishes) > 1:
                    ph *= 0.8
                if wd == "Sunday" and meal == "lunch":
                    ph *= 1.06
                if sp == "exam":
                    ph *= 1.05
                if sp == "festival" and c == "sweet":
                    ph *= 1.3
                demand = ph * head * float(np.exp(rng.normal(0, 0.08)))
                # the mess cooks from a rough guess: category portion, guessed headcount, a margin
                guess = SERVED_PER_HEAD[c] * head * (1 + rng.normal(0, 0.05)) * (1 + rng.normal(0, 0.05))
                cooked = round(max(guess * rng.uniform(1.05, 1.30), 0.5), 1)
                served = min(demand, cooked)
                leftover = round(cooked - served, 1)
                b = bin_rate[d] * served if c != "drink" else 0.0
                bin_total += b
                prod.append({"date": day, "meal": meal, "dish": d, "cooked_kg": cooked,
                             "leftover_kg": leftover, "leftover_group": "", "is_synthetic": True})
                truth.append({"date": day, "meal": meal, "dish": d, "true_demand_kg": round(demand, 3),
                              "true_served_kg": round(served, 3), "true_bin_kg": round(b, 3)})
            bin_kg = round(max(bin_total + rng.normal(0, 0.3), 0.0), 1)
            meals.append({"date": day, "meal": meal, "headcount": head, "bin_kg": bin_kg,
                          "special_day": sp, "is_synthetic": True})

            if day >= photo_from:
                signal += photo_rows(day, meal, dishes, cat, cfg, truth, rng, s["photos_per_meal"])

    prod = pd.DataFrame(prod)
    prod = add_mess(prod, rng)
    status = photo_status(signal, meals, photo_from, s["photos_per_meal"])
    params = pd.DataFrame({"dish": all_dishes, "category": [cat[norm(d)] for d in all_dishes],
                           "popularity": [round(popularity[d], 3) for d in all_dishes],
                           "true_bin_rate": [round(bin_rate[d], 3) for d in all_dishes]})
    params["planted_high_bin"] = params["dish"].map(norm).isin(planted_bin)
    params["planted_drop"] = params["dish"] == drop_dish
    params["is_synthetic"] = True
    truth = pd.DataFrame(truth)
    truth["is_synthetic"] = True
    return {"meals": pd.DataFrame(meals), "production": prod, "menu": pd.DataFrame(menu_rows),
            "plate_signal": pd.DataFrame(signal), "photo_status": status,
            "TRUTH_dish_params": params, "TRUTH_dish_meals": truth}


def photo_status(signal, meals, photo_from, n_photos):
    """One row per photo, like vision's photo_status.csv. Photos with no signal rows are empty plates."""
    has = {r["photo_id"]: 0 for r in signal}
    for r in signal:
        has[r["photo_id"]] += 1
    rows = []
    for m in meals:
        if m["date"] < photo_from:
            continue
        for p in range(n_photos):
            pid = f"{m['date']}_{m['meal']}_{p:02d}"
            n = has.get(pid, 0)
            rows.append({"date": m["date"], "meal": m["meal"], "photo_id": pid, "status": "ok" if n else "empty",
                         "scale_ref": "thali", "n_classes": n, "model_version": "SYNTHETIC_v0", "is_synthetic": True})
    return pd.DataFrame(rows)


def photo_rows(day, meal, dishes, cat, cfg, truth, rng, n_photos):
    to_vision = cfg["category_to_vision"]
    off = set(cfg["not_on_thali"])
    meal_truth = [t for t in truth if t["date"] == day and t["meal"] == meal]
    by_class = {}
    for t in meal_truth:
        c = cat[norm(t["dish"])]
        if c in off:
            continue
        v = to_vision.get(c, "other")
        by_class[v] = by_class.get(v, 0.0) + t["true_bin_kg"]
    total = sum(by_class.values())
    if total <= 0:
        return []
    classes = sorted(by_class)
    share = np.array([by_class[c] / total for c in classes])
    rows = []
    for p in range(n_photos):
        noisy = rng.dirichlet(share * 20 + 0.05)
        plate_left = rng.uniform(0.0, 0.25)
        if plate_left < 0.02:
            continue   # empty plate: no rows, only a photo_status row (added in generate)
        for c, sh in zip(classes, noisy):
            area = sh * plate_left
            level = int(np.digitize(area, [0.01, 0.04, 0.08]))
            rows.append({"date": day, "meal": meal, "photo_id": f"{day}_{meal}_{p:02d}", "cls": c,
                         "area_frac": round(area, 4), "leftover_level": level,
                         "leftover_share": round(float(sh), 4), "conf": round(rng.uniform(0.35, 0.95), 2),
                         "model_version": "SYNTHETIC_v0", "is_synthetic": True})
    return rows


def add_mess(prod, rng):
    """A few of the problems real registers have, so cleaning gets tested."""
    prod = prod.astype({"cooked_kg": object, "leftover_kg": object})
    n = len(prod)
    idx = rng.choice(n, size=n // 50, replace=False)
    for i in idx:
        d = prod.at[i, "dish"]
        prod.at[i, "dish"] = "chapathi" if d == "Chapati" else "  " + d.lower() + " "
    zero = prod.index[prod["leftover_kg"] == 0.0]
    for i in zero[: len(zero) // 3]:
        prod.at[i, "leftover_kg"] = "Nil"
    for i in rng.choice(n, size=10, replace=False):
        if isinstance(prod.at[i, "leftover_kg"], float):
            prod.at[i, "leftover_kg"] = f"{int(round(prod.at[i, 'leftover_kg'] * 1000))} g"
    # some meals write one leftover figure for two dishes
    keys = prod[["date", "meal"]].drop_duplicates().sample(frac=0.05, random_state=1)
    for r in keys.itertuples():
        rows = prod[(prod["date"] == r.date) & (prod["meal"] == r.meal)].index[:2]
        vals = [prod.at[i, "leftover_kg"] for i in rows]
        if len(rows) == 2 and all(isinstance(v, float) for v in vals):
            total = round(sum(vals), 1)
            for i in rows:
                prod.at[i, "leftover_kg"] = total
                prod.at[i, "leftover_group"] = "g1"
    return prod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=None)
    ap.add_argument("--out", default="data/synthetic/SYNTHETIC_six_months")
    args = ap.parse_args()
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = generate(months=args.months)
    for name, df in data.items():
        df.to_csv(out / f"{name}.csv", index=False)
    print(f"SYNTHETIC: wrote {len(data['meals'])} meals and {len(data['production'])} dish rows to {out}")


if __name__ == "__main__":
    main()
