"""Judge the menu engine in the simulator, and replay the weekly loop.

    python menu_sim.py evaluate --seeds 7 11 23 42 101          # optimised vs historical vs random weeks
    python menu_sim.py replay --data data/synthetic/SYNTHETIC_v3_seed7   # 5 Oct -> 29 Nov, week by week

evaluate: for each seed and each week from 5 Oct to 23 Nov 2026, score three menus by the
    generator's hidden truth (expected plate waste + pot leftover, kg): the engine's week (planned
    only from data before that week), the historical week the generator served, and n random valid
    weeks with the same slots. Also counts rule violations for every method and checks that the
    planted high-waste dishes are dropped and the planted popular ones kept.
replay: the closed loop. Start from the data before 5 Oct, plan a week, "serve" it in the
    simulator (outcomes with noise), append the records, re-plan the next week, until 29 Nov.

All results are "in the simulator", a world calibrated to the real export but whose dish layer is
assumed. Never present them as measured waste reduction.
"""
import argparse
import shutil

import numpy as np
import pandas as pd

import menu_engine
from synth_generate import Simulator, folder_name
from utils import OUT_ROOT, banner, load_config, resolve

MEALS = menu_engine.MEALS


def week_starts(first="2026-10-05", last="2026-11-23"):
    return pd.date_range(first, last, freq="7D").strftime("%Y-%m-%d").tolist()


def sim_score(sim, menu):
    """Expected waste (kg) and kg eaten of a menu (date, meal, dish) by the simulator's hidden truth."""
    waste = eaten = 0.0
    for (date, meal), g in menu.groupby(["date", "meal"]):
        e = sim.dish_expect(date, meal, list(g["dish"]), as_frame=False)
        waste += float(np.sum(e["plate_waste"]) + np.sum(e["leftover"]))
        eaten += float(np.sum(e["served"]))
    return waste, eaten


def random_week(rng, slots, staples, eff, sc, dates, before):
    """A random menu with the same slots that keeps the repeat and consecutive-day rules where it can."""
    used = {k: set(v) for k, v in before.items()}       # (dish, meal) -> dates
    used_day = {}
    for (dish, meal), ds in before.items():
        used_day.setdefault(dish, set()).update(ds)
    rows = []
    for date in dates:
        for meal in MEALS:
            for s in staples.get(meal, []):
                rows.append((date, meal, s, True))
        for (dt, meal, cat, count, opts) in [s for s in slots if s[0] == date]:
            w = eff.get((meal, cat), 5)
            prev = (pd.Timestamp(date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

            def ok(dish):
                last = [x for x in used.get((dish, meal), set()) if 0 < (pd.Timestamp(date) - pd.Timestamp(x)).days < w]
                consec = w >= 2 and (prev in used_day.get(dish, set()) or date in used_day.get(dish, set()))
                return not last and not consec

            order = list(rng.permutation(opts))
            pick = [x for x in order if ok(x)][:count]
            pick += [x for x in order if x not in pick][:count - len(pick)]
            for dish in pick:
                rows.append((date, meal, dish, False))
                used.setdefault((dish, meal), set()).add(date)
                used_day.setdefault(dish, set()).add(date)
    return pd.DataFrame(rows, columns=["date", "meal", "dish", "staple"])


def evaluate_seed(folder, n_random=100, weeks=None, cfg=None, overrides=None):
    cfg = cfg or load_config()
    sim = Simulator.from_folder(folder)
    d = menu_engine.load(folder, cfg)
    rng = np.random.default_rng(int(sim.p["seed"]))
    planted = pd.DataFrame(sim.p["dishes"]).set_index("dish")["planted"]
    hist_menu = d["menu"]
    rows, rules, plant = [], [], []
    for start in weeks or week_starts():
        dates = pd.date_range(start, periods=7).strftime("%Y-%m-%d").tolist()
        menu, rep = menu_engine.plan(folder, start, 7, d=d, cfg=cfg, write=False, overrides=overrides)
        hist = hist_menu[hist_menu["date"].isin(dates)][["date", "meal", "dish"]]
        w_opt, e_opt = sim_score(sim, menu)
        w_hist, e_hist = sim_score(sim, hist)
        # random weeks on the same slots
        prod, _ = menu_engine.history(d, start)
        pattern, staples = menu_engine.slot_pattern(prod, cfg, start)
        scores = menu_engine.dish_scores(d, start, cfg)
        cands = scores.groupby(["meal", "category"])["dish"].apply(list).to_dict()
        slots = []
        for date in dates:
            wd = pd.Timestamp(date).day_name()
            for meal in MEALS:
                for cat, count in pattern.get((meal, wd), {}).items():
                    opts = [x for x in cands.get((meal, cat), []) if x not in staples.get(meal, [])]
                    if opts:
                        slots.append((date, meal, cat, count, opts))
        eff = menu_engine.effective_windows(d, start, cfg)
        lo = (pd.Timestamp(start) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        before = prod[prod["date"] >= lo].groupby(["dish", "meal"])["date"].apply(set).to_dict()
        rand_w, rand_v = [], []
        for _ in range(n_random):
            rm = random_week(rng, slots, staples, eff, scores.set_index(["dish", "meal"]), dates, before)
            rand_w.append(sim_score(sim, rm)[0])
            rand_v.append(sum(menu_engine.check_rules(rm, cfg, d, start).values()))
        rows.append({"seed": sim.p["seed"], "week": start, "engine_waste_kg": w_opt, "historical_waste_kg": w_hist,
                     "random_mean_waste_kg": float(np.mean(rand_w)), "random_p10_waste_kg": float(np.quantile(rand_w, 0.1)),
                     "random_p90_waste_kg": float(np.quantile(rand_w, 0.9)),
                     "engine_pct_better_than_random": float(np.mean(np.array(rand_w) > w_opt) * 100)})
        hist_v = menu_engine.check_rules(hist, cfg, d, start)
        rules.append({"seed": sim.p["seed"], "week": start, "method": "engine", **rep["violations"]})
        rules.append({"seed": sim.p["seed"], "week": start, "method": "historical", **hist_v})
        rules.append({"seed": sim.p["seed"], "week": start, "method": "random (mean of total)",
                      "total": float(np.mean(rand_v))})
        for method, m in [("engine", menu), ("historical", hist)]:
            tag = m["dish"].map(planted).fillna("")
            plant.append({"seed": sim.p["seed"], "week": start, "method": method,
                          "planted_high_waste_served": int((tag == "high_waste").sum()),
                          "planted_popular_served": int((tag == "popular").sum())})
    res = pd.DataFrame(rows)
    res["reduction_vs_historical_pct"] = 100 * (1 - res["engine_waste_kg"] / res["historical_waste_kg"])
    res["reduction_vs_random_pct"] = 100 * (1 - res["engine_waste_kg"] / res["random_mean_waste_kg"])
    rules = pd.DataFrame(rules).fillna(0)
    if "total" not in rules:
        rules["total"] = 0
    vcols = [c for c in rules.columns if c not in ["seed", "week", "method", "total"]]
    rules.loc[rules["method"] != "random (mean of total)", "total"] = rules[vcols].sum(axis=1)
    return res, rules, pd.DataFrame(plant)


def evaluate(seeds, n_random=100, prefix="SYNTHETIC_v3", out=None):
    out = out or OUT_ROOT / "outputs" / f"{prefix}_menu_eval"
    out.mkdir(parents=True, exist_ok=True)
    res, rules, plant = [], [], []
    for seed in seeds:
        r, ru, p = evaluate_seed(folder_name(prefix, seed), n_random)
        res.append(r)
        rules.append(ru)
        plant.append(p)
        print(f"seed {seed}: engine {r['engine_waste_kg'].sum():.0f} kg vs historical "
              f"{r['historical_waste_kg'].sum():.0f} kg ({r['reduction_vs_historical_pct'].mean():.1f}%)")
    res, rules, plant = pd.concat(res), pd.concat(rules), pd.concat(plant)
    res.round(2).to_csv(out / "sim_weekly.csv", index=False)
    rules.to_csv(out / "rule_checks.csv", index=False)
    plant.to_csv(out / "planted_check.csv", index=False)
    by_seed = res.groupby("seed").agg(engine_kg=("engine_waste_kg", "sum"), historical_kg=("historical_waste_kg", "sum"),
                                      random_kg=("random_mean_waste_kg", "sum"))
    by_seed["reduction_vs_historical_pct"] = 100 * (1 - by_seed["engine_kg"] / by_seed["historical_kg"])
    by_seed["reduction_vs_random_pct"] = 100 * (1 - by_seed["engine_kg"] / by_seed["random_kg"])
    by_seed = by_seed.round(1).reset_index()
    by_seed.to_csv(out / "sim_by_seed.csv", index=False)
    viol = rules.groupby("method")["total"].sum().reset_index()
    pl = plant.groupby("method")[["planted_high_waste_served", "planted_popular_served"]].sum().reset_index()
    red = by_seed["reduction_vs_historical_pct"]
    text = banner(True) + f"""# Menu engine in the simulator ({len(seeds)} seeds, weeks {res['week'].min()} to {res['week'].max()})

**In a simulator calibrated to six months of real waste data, the engine's menus cut expected waste
(plate waste + pot leftover) by {red.mean():.1f}% against the historical menu (range {red.min():.1f}% to
{red.max():.1f}% across seeds), with {int(rules.loc[rules['method'] == 'engine', 'total'].sum())} rule violations.**
This is a simulator result: the dish layer (which dish is popular, which is wasted) is assumed.

## By seed (kg over all weeks)
{by_seed.to_markdown(index=False)}

The engine beats on average {res['engine_pct_better_than_random'].mean():.0f}% of {n_random} random valid menus per week.

## Rule violations (all weeks, all seeds)
{viol.to_markdown(index=False)}

## Planted dishes (servings over all weeks)
{pl.to_markdown(index=False)}
The planted high-waste dishes should be served less by the engine than in the historical menu,
and the planted popular dishes about as often or more.
"""
    (out / "sim_report.md").write_text(text)
    return by_seed, rules, plant


# ---------------------------------------------------------------- replay (closed loop)
def realize(sim, menu, rng):
    """Serve a planned menu in the simulator: one day's registers with noise."""
    meals_rows, prod_rows = [], []
    p = sim.p
    for (date, meal), g in menu.groupby(["date", "meal"], sort=True):
        e = sim.dish_expect(date, meal, list(g["dish"]), as_frame=False)
        H = sim.headcount(date, meal)
        Hr = H * float(np.exp(rng.normal(0, p["headcount_noise_sd"])))
        state, special = sim.day_info(date)
        n = len(e["dish"])
        served = np.asarray(e["served"]) * Hr / H * np.exp(rng.normal(0, p["dish_noise_sd"]["served"], n))
        lo = np.asarray(e["leftover"]) * np.exp(rng.normal(0, p["noise_sd"]["leftover_kg"][state][meal]))
        lo = lo * np.exp(rng.normal(0, p["dish_noise_sd"]["leftover"], n))
        pw = float(np.sum(e["plate_waste"])) * np.exp(rng.normal(0, p["noise_sd"]["plate_waste_kg"][state][meal]))
        meals_rows.append({"date": date, "meal": meal, "headcount": int(round(Hr)), "bin_kg": round(pw, 1),
                           "special_day": special, "term": state, "is_synthetic": True})
        for j, dish in enumerate(e["dish"]):
            prod_rows.append({"date": date, "meal": meal, "dish": dish, "cooked_kg": round(served[j] + lo[j], 1),
                              "leftover_kg": round(lo[j], 1), "leftover_group": "", "note": "loop replay",
                              "is_synthetic": True})
    return meals_rows, prod_rows


def replay(data_dir, first="2026-10-05", last="2026-11-23", cfg=None):
    cfg = cfg or load_config()
    src = resolve(data_dir)
    sim = Simulator.from_folder(src)
    rng = np.random.default_rng(int(sim.p["seed"]) + 99)
    work = OUT_ROOT / "replay" / f"{src.name}_replay"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for name in ["meals.csv", "production.csv", "menu.csv"]:
        df = pd.read_csv(src / name, dtype=str, keep_default_na=False)
        df[df["date"] < first].to_csv(work / name, index=False)
    for name in ["cleaning.yaml", "hall_meals.csv", "sim_params.json"]:
        if (src / name).exists():
            shutil.copy(src / name, work / name)
    hist_menu = pd.read_csv(src / "menu.csv")
    rows = []
    for start in week_starts(first, last):
        dates = pd.date_range(start, periods=7).strftime("%Y-%m-%d").tolist()
        d = menu_engine.load(work, cfg)
        menu, rep = menu_engine.plan(work, start, 7, d=d, cfg=cfg, write=False)
        hist = hist_menu[hist_menu["date"].isin(dates)]
        w_opt, _ = sim_score(sim, menu)
        w_hist, _ = sim_score(sim, hist)
        mr, pr = realize(sim, menu, rng)
        menu_engine.log_day(work, mr, pr)
        logged = pd.DataFrame(mr)
        rows.append({"week": start, "planned_from_data_to": (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     "engine_expected_waste_kg": round(w_opt, 1), "historical_expected_waste_kg": round(w_hist, 1),
                     "logged_bin_kg": round(logged["bin_kg"].sum(), 1),
                     "logged_leftover_kg": round(sum(r["leftover_kg"] for r in pr), 1),
                     "forecast_headcount": int(menu.drop_duplicates(["date", "meal"])["headcount_p50"].sum()),
                     "logged_headcount": int(logged["headcount"].sum()),
                     "violations": sum(rep["violations"].values()), "rule_breaks": len(rep["rule_breaks"])})
        print(rows[-1])
    res = pd.DataFrame(rows)
    res["is_synthetic"] = True
    out = OUT_ROOT / "outputs" / src.name / "menu_engine"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "replay_weekly.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--seeds", type=int, nargs="*")
    e.add_argument("--n-random", type=int, default=100)
    e.add_argument("--prefix", default="SYNTHETIC_v3")
    r = sub.add_parser("replay")
    r.add_argument("--data", default="data/synthetic/SYNTHETIC_v3_seed7")
    args = ap.parse_args()
    if args.cmd == "evaluate":
        by_seed, _, _ = evaluate(args.seeds or load_config()["synthetic_v3"]["seeds"], args.n_random, args.prefix)
        print(by_seed.to_string(index=False))
    else:
        replay(args.data)


if __name__ == "__main__":
    main()
