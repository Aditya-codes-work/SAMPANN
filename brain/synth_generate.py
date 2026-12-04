"""SYNTHETIC generator v3: a simulator calibrated to the real campus export.

    python synth_generate.py                          # all seeds in config, calibration apr_sep
    python synth_generate.py --seeds 7 --window apr_jun --out-prefix SYNTHETIC_v3cal
    python synth_generate.py --seeds 7 --scenario attendance_minus20
    python synth_generate.py --seeds 7 --plates       # also ~1M individual plate records (parquet)

What is real and what is assumed
    Calibrated to the export (calibration/calibration_<window>.json, aggregates only):
        plate waste and leftover per meal for term / summer_sem / break / changeover, their
        spread, the weekday shape, day-to-day persistence (lag-1 and lag-7), the leftover split
        between categories, and the hall-to-hall spread of leftovers.
    Assumed (config.yaml synthetic_v3, written down so they can be argued with):
        hall capacities and attendance (headcount), portions (cooked kg), each dish's hidden
        popularity and waste propensity, festivals and exams, Oct-Nov 2026 and the back-cast years.

The simulator is also the judge of the menu engine: Simulator.dish_expect() gives the expected
plate waste and leftover of any menu, so an optimised week can be compared with the historical one
"in the simulator". Never present those numbers as measured waste.

Writes data/synthetic/<prefix>_seed<N>[_<scenario>]/ with the template files the brain reads
(meals, production, menu, plate_signal, photo_status), campus_meals.csv in the waste_meals shape,
hall_meals.csv, TRUTH_* files and sim_params.json. Every row has is_synthetic = true.
"""
import argparse
import json

import numpy as np
import pandas as pd

import synth_calendar
import synth_calibrate
from utils import load_config, norm, resolve

MEALS = ["breakfast", "lunch", "dinner"]
VERSION = "gen_v3"
SKIP_CATEGORIES = {"condiment"}
README = """# SYNTHETIC data (generator v3, seed {seed}{scen})

Synthetic, calibrated to the Apr-Sep 2026 campus export (calibration window: {window}).
Nothing in this folder was measured. Do not copy any of it into data/real/.

Segments: backcast = {start} to 2026-03-31 (synthetic back-cast, never used for calibration or
headline scores); mirror = 2026-04-01 to 2026-09-30 (same calendar as the real export);
extension = 2026-10-01 to {end} (synthetic until the caterer's export for those months arrives).

Assumptions: config.yaml synthetic_v3 and data/campus/calendar_full.csv (source = assumed).
"""


def _logn(rng, sd, size=None):
    return np.exp(rng.normal(0, sd, size))


class Simulator:
    """Hidden truth of one synthetic world. Same seed + same calibration = same world."""

    def __init__(self, params, calendar):
        self.p = params
        self.cal = calendar.set_index("date")
        self._index()

    def _index(self):
        self.dish = pd.DataFrame(self.p["dishes"]).set_index("dish")
        self._d = {r["dish"]: (r["category"], r["popularity"], r["waste_propensity"], r["vision_class"])
                   for r in self.p["dishes"]}
        self._day = {d: (r["term"], r["special_day"]) for d, r in self.cal.iterrows()}

    # ---- building ----
    @classmethod
    def build(cls, cfg, calib, seed, calendar, scenario=None):
        s = cfg["synthetic_v3"]
        rng = np.random.default_rng(seed)
        info = pd.read_csv(resolve("mappings/dish_info.csv"), dtype=str, keep_default_na=False)
        info = info[~info["category"].isin(SKIP_CATEGORIES)]
        to_vision = cfg["category_to_vision"]
        dishes = []
        for r in info.itertuples():
            vc = r.vision_class or ("" if r.category in cfg["not_on_thali"] else to_vision.get(r.category, "other"))
            z_pop, z_w = float(rng.normal(0, s["popularity_sd"])), float(rng.normal(0, s["waste_sd"]))
            m_pop, m_w, planted = 1.0, 1.0, ""
            if r.dish in s["planted_high_waste"]:
                m_w, planted = 2.0, "high_waste"
            if r.dish in s["planted_popular"]:
                m_pop, m_w, planted = 1.3, 0.6, "popular"
            dishes.append({"dish": r.dish, "category": r.category, "vision_class": vc, "z_pop": z_pop,
                           "z_w": z_w, "m_pop": m_pop, "m_w": m_w, "planted": planted})

        lv = calib["levels"]
        term = lv["term"]

        def ratio(state, meal, t):
            st = lv.get(state) or lv.get("break")
            return st[meal][t]["mean"] / term[meal][t]["mean"]

        states = sorted(set(calendar["term"]))
        state_hc, state_lo, cv = {}, {}, {}
        for st in states:
            src = st if st in lv else "break"           # winter_break behaves like the summer break (assumed)
            state_hc[st] = {m: ratio(src, m, "plate_waste_kg") for m in MEALS}
            state_lo[st] = {m: ratio(src, m, "leftover_kg") / ratio(src, m, "plate_waste_kg") for m in MEALS}
            cv[st] = {m: {t: lv[src][m][t]["sd"] / max(lv[src][m][t]["mean"], 0.1)
                          for t in ["plate_waste_kg", "leftover_kg"]} for m in MEALS}

        cap = s["halls"]
        mean_cap = np.mean(list(cap.values()))
        hs = calib.get("hall_spread") or {"min_over_mean": 0.75, "max_over_mean": 1.45}
        gamma = np.log(hs["max_over_mean"]) / np.log(max(cap.values()) / mean_cap)
        hall_lo = {h: float((c / mean_cap) ** gamma * _logn(rng, 0.10)) for h, c in cap.items()}

        scen = (s["scenarios"].get(scenario) or {}) if scenario else {}
        params = {
            "version": VERSION, "seed": seed, "window": calib["window"], "scenario": scenario or "",
            "halls": cap, "hall_leftover_mult": hall_lo, "attendance": s["attendance_term"],
            "portion": s["portion_kg"], "plate_rate": s["plate_waste_rate"],
            "leftover_pop_power": s["leftover_pop_power"],
            "state_headcount": state_hc, "state_leftover_adj": state_lo, "cv": cv,
            "weekday_pw": calib["weekday_ratio_term"]["plate_waste_kg"],
            "weekday_lo": calib["weekday_ratio_term"]["leftover_kg"],
            "special": s["special_effects"], "persistence": calib["persistence"],
            "resid_corr": calib["resid_corr_plate_leftover"],
            "scenario_attendance": scen.get("attendance", 1.0), "scenario_from": s["scenario_from"],
            "alpha": {m: 1.0 for m in MEALS}, "beta": {m: 1.0 for m in MEALS},
            "leftover_rate": {c: 1.0 for c in s["portion_kg"]},
            "noise_sd": {}, "dish_noise_sd": s["dish_noise_sd"], "headcount_noise_sd": s["headcount_noise_sd"],
            "dishes": dishes, "targets": {m: {t: term[m][t]["mean"] for t in ["plate_waste_kg", "leftover_kg"]}
                                          for m in MEALS},
            "leftover_share": calib["leftover_category_share_term"], "dish_spread": 1.0,
            "appetite": {m: 1.0 for m in MEALS},
            "anchor": None,
        }
        rec = calib.get("recent_term_level")
        if rec:
            # after the calibration window, continue from the level of its last 28 term days
            params["anchor"] = {"from": (pd.Timestamp(calib["dates"][1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                                "pw": {m: rec[m]["plate_waste_kg"] / term[m]["plate_waste_kg"]["mean"] for m in MEALS},
                                "lo": {m: rec[m]["leftover_kg"] / term[m]["leftover_kg"]["mean"] for m in MEALS}}
        sim = cls.__new__(cls)
        sim.p, sim.cal = params, calendar.set_index("date")
        sim.set_spread(1.0)
        return sim

    def set_spread(self, k):
        """Scale how different dishes are from each other (planted multipliers stay as they are)."""
        self.p["dish_spread"] = k
        for d in self.p["dishes"]:
            d["popularity"] = round(float(np.exp(k * d["z_pop"]) * d["m_pop"]), 4)
            d["waste_propensity"] = round(float(np.exp(k * d["z_w"]) * d["m_w"]), 4)
        self._index()

    def menu_spread(self, menus):
        """log-sd of the expected meal totals across term days, per meal and target."""
        rows = [(d, m, ds) for (d, m), ds in menus.items() if self._day[d][0] == "term" and not self._day[d][1]]
        out = []
        for d, m, ds in rows:
            e = self.dish_expect(d, m, ds, as_frame=False)
            out.append((m, float(np.sum(e["plate_waste"])), float(np.sum(e["leftover"]))))
        df = pd.DataFrame(out, columns=["meal", "pw", "lo"])
        return df.groupby("meal")[["pw", "lo"]].agg(lambda x: np.log(x / x.mean()).std())

    def to_json(self):
        return json.dumps(self.p, indent=1)

    @classmethod
    def from_folder(cls, folder):
        folder = resolve(folder)
        params = json.loads((folder / "sim_params.json").read_text())
        cal = synth_calendar.build()
        if params.get("extra_festivals"):
            cal = add_festivals(cal, params["extra_festivals"])
        return cls(params, cal)

    # ---- expectations ----
    def day_info(self, date):
        return self._day[date]

    def headcount(self, date, meal):
        p = self.p
        state, special = self.day_info(date)
        h = sum(p["halls"].values()) * p["attendance"][meal] * p["state_headcount"][state][meal]
        h *= p["special"].get(special, {}).get("attendance", 1.0) if special else 1.0
        if date >= p["scenario_from"]:
            h *= p["scenario_attendance"]
        return h

    def dish_expect(self, date, meal, dishes, headcount=None, as_frame=True):
        """Expected served, plate waste and leftover kg per dish for this menu. Unknown dishes get
        their category's average dish."""
        p = self.p
        state, special = self.day_info(date)
        wd = pd.Timestamp(date).day_name()
        H = self.headcount(date, meal) if headcount is None else headcount
        rows = []
        for d in dishes:
            r = self._d.get(d)
            if r is None:
                r = ("unknown", 1.0, 1.0, "other")
            if r[0] in SKIP_CATEGORIES:
                continue
            rows.append((d,) + r)
        if not rows:
            e = pd.DataFrame(columns=["dish", "category", "vision_class", "pop", "w", "served", "plate_waste",
                                      "leftover"])
            return e if as_frame else e.to_dict("list")
        names, cats, pops, ws, vcs = zip(*rows)
        cnt = {}
        for c in cats:
            cnt[c] = cnt.get(c, 0) + 1
        pops, ws = np.array(pops, float), np.array(ws, float)
        crowd = np.array([cnt[c] for c in cats], float) ** -0.6
        portion = np.array([p["portion"].get(c, p["portion"]["unknown"]) for c in cats])
        rate = np.array([p["plate_rate"].get(c, p["plate_rate"]["unknown"]) for c in cats])
        lr = np.array([p["leftover_rate"].get(c, p["leftover_rate"].get("unknown", 0.0)) for c in cats])
        sp_pw = p["special"].get(special, {}).get("plate_waste", 1.0) if special else 1.0
        # students eat about the same amount per meal whatever is on it: the menu decides the split.
        # The same for the bin and the pots: the category mix sets how the meal's waste is split, and
        # only the dishes' own popularity and waste propensity move the meal total.
        raw = portion * pops * crowd
        share = raw / raw.sum()
        served = H * p["appetite"][meal] * share
        k_pw = share * rate
        pw = (H * p["appetite"][meal] * k_pw * ws / max(k_pw.sum(), 1e-12)
              * p["alpha"][meal] * p["weekday_pw"][wd] * sp_pw)
        q = portion * crowd * lr
        lo = (H * p["appetite"][meal] * q * pops ** -p["leftover_pop_power"] * ws ** 0.3 / max(q.sum(), 1e-12)
              * p["beta"][meal] * p["state_leftover_adj"][state][meal] * p["weekday_lo"][wd])
        anc = p.get("anchor")
        if anc and date >= anc["from"]:
            pw, lo = pw * anc["pw"][meal], lo * anc["lo"][meal]
        out = {"dish": list(names), "category": list(cats), "vision_class": list(vcs), "pop": pops, "w": ws,
               "served": served, "plate_waste": pw, "leftover": lo}
        return pd.DataFrame(out) if as_frame else out

    def menu_waste(self, date, meal, dishes):
        e = self.dish_expect(date, meal, dishes)
        return float(e["plate_waste"].sum() + e["leftover"].sum()) if len(e) else 0.0

    # ---- calibration of the scales ----
    def fit_scales(self, menus):
        """menus: {(date, meal): [dishes]}. Sets leftover_rate per category and alpha/beta per meal so
        that term days without a special day match the real per-meal means and category shares."""
        p = self.p
        rows = [(d, m, ds) for (d, m), ds in menus.items()
                if self._day[d][0] == "term" and not self._day[d][1]]
        share = p["leftover_share"]
        tot = {m: [] for m in MEALS}
        for d, m, ds in rows:
            cats = [self._d.get(x, ("unknown",))[0] for x in ds]
            cats = [c for c in cats if c not in SKIP_CATEGORIES]
            cnt = {c: cats.count(c) for c in set(cats)}
            tot[m].append(sum(p["portion"].get(c, p["portion"]["unknown"]) * cnt[c] ** -0.6 for c in cats))
        p["appetite"] = {m: float(np.mean(v)) for m, v in tot.items()}
        for _ in range(3):
            exp = pd.concat([self.dish_expect(d, m, ds).assign(meal=m) for d, m, ds in rows], ignore_index=True)
            by_cat = exp.groupby("category")["leftover"].sum()
            total = by_cat.sum()
            for c in p["leftover_rate"]:
                if c in by_cat.index and by_cat[c] > 0:
                    target = max(share.get(c, 0.0), 0.002)
                    p["leftover_rate"][c] *= target / (by_cat[c] / total)
            exp = pd.concat([self.dish_expect(d, m, ds).assign(meal=m, date=d) for d, m, ds in rows],
                            ignore_index=True)
            per = exp.groupby(["date", "meal"])[["plate_waste", "leftover"]].sum().groupby("meal").mean()
            for m in MEALS:
                p["alpha"][m] *= p["targets"][m]["plate_waste_kg"] / per.loc[m, "plate_waste"]
                p["beta"][m] *= p["targets"][m]["leftover_kg"] / per.loc[m, "leftover"]
        # noise: what is left of the real spread after the menu's own variation
        exp = pd.concat([self.dish_expect(d, m, ds).assign(meal=m, date=d) for d, m, ds in rows], ignore_index=True)
        per = exp.groupby(["date", "meal"])[["plate_waste", "leftover"]].sum().reset_index()
        for t, col in [("plate_waste_kg", "plate_waste"), ("leftover_kg", "leftover")]:
            menu_sd = per.groupby("meal")[col].apply(lambda s: np.log(s / s.mean()).std()).to_dict()
            p["noise_sd"][t] = {}
            for st, by_meal in p["cv"].items():
                p["noise_sd"][t][st] = {}
                for m in MEALS:
                    tot = np.log1p(by_meal[m][t])
                    left = tot ** 2 - (menu_sd.get(m, 0.0) ** 2 if st == "term" else 0.0)
                    p["noise_sd"][t][st][m] = float(np.sqrt(max(left, 0.3 * tot ** 2)))
        self._index()


def add_festivals(cal, n, seed=0, start="2026-04-01"):
    cal = cal.copy()
    rng = np.random.default_rng(seed)
    pick = cal[(cal["date"] >= start) & (cal["special_day"] == "") & (cal["term"] == "term")]
    idx = rng.choice(pick.index, size=min(n, len(pick)), replace=False)
    cal.loc[idx, ["special_day", "festival"]] = ["festival", "extra (stress scenario)"]
    return cal


def historical_menus(cal, info, rng, swap_prob):
    """A plausible menu for every day: the real 1-15 Oct menu by weekday, with dishes swapped
    inside their category, like a mess that rotates its sabzis and dals."""
    real = pd.read_csv(resolve("data/real/menu.csv"), dtype=str, keep_default_na=False)
    cat = dict(zip(info["dish"].map(norm), info["category"]))
    canon = dict(zip(info["dish"].map(norm), info["dish"]))
    real["dish"] = real["dish"].map(lambda d: canon.get(norm(d), d.strip()))
    real["category"] = real["dish"].map(lambda d: cat.get(norm(d), "unknown"))
    real = real[~real["category"].isin(SKIP_CATEGORIES)]
    real["weekday"] = pd.to_datetime(real["date"]).dt.day_name()
    days = real.groupby("meal")["date"].nunique()
    staples = {}
    for meal, g in real.groupby("meal"):
        share = g.groupby("dish")["date"].nunique() / days[meal]
        staples[meal] = set(share[share >= 0.8].index)
    pool = real.groupby(["meal", "category"])["dish"].apply(lambda s: sorted(set(s))).to_dict()
    seen = set(real["dish"])
    for r in info.itertuples():          # dishes not on the 1-15 Oct menu join the lunch and dinner pools
        if r.dish not in seen and r.category in {"sabzi", "dal_legume", "rice", "sweet", "flatbread"}:
            for meal in ["lunch", "dinner"]:
                pool.setdefault((meal, r.category), []).append(r.dish)
    template = {wd: sorted(g["date"].unique()) for wd, g in real.groupby("weekday")}
    by_day = {k: list(g["dish"]) for k, g in real.groupby(["date", "meal"])}
    sweets = sorted(info.loc[info["category"] == "sweet", "dish"])

    menus = {}
    for r in cal.itertuples():
        wd = pd.Timestamp(r.date).day_name()
        tday = template[wd][rng.integers(len(template[wd]))]
        for meal in MEALS:
            base = by_day.get((tday, meal), [])
            out = []
            for d in base:
                c = cat.get(norm(d), "unknown")
                opts = [x for x in pool.get((meal, c), []) if x not in base and x not in out]
                if d not in staples.get(meal, set()) and opts and rng.random() < swap_prob:
                    d = opts[rng.integers(len(opts))]
                if d not in out:
                    out.append(d)
            if r.special_day == "festival" and meal != "breakfast" and not any(cat.get(norm(x)) == "sweet" for x in out):
                out.append(sweets[rng.integers(len(sweets))])
            menus[(r.date, meal)] = out
    return menus, staples


def ar_series(n, phi1, phi7, rng, burn=60):
    e = rng.normal(0, 1, n + burn)
    x = np.zeros(n + burn)
    for t in range(n + burn):
        x[t] = e[t] + (phi1 * x[t - 1] if t >= 1 else 0) + (phi7 * x[t - 7] if t >= 7 else 0)
    x = x[burn:]
    return (x - x.mean()) / x.std()


def generate(seed, window="apr_sep", scenario=None, cfg=None, plates=False):
    cfg = cfg or load_config()
    s = cfg["synthetic_v3"]
    calib = synth_calibrate.load(window)
    cal = synth_calendar.build()
    cal = cal[(cal["date"] >= s["start"]) & (cal["date"] <= s["end"])].reset_index(drop=True)
    scen = (s["scenarios"].get(scenario) or {}) if scenario else {}
    full_cal = synth_calendar.build()
    if scen.get("extra_festivals"):
        cal = add_festivals(cal, scen["extra_festivals"], seed, s["scenario_from"])
        full_cal = add_festivals(full_cal, scen["extra_festivals"], seed, s["scenario_from"])
    rng = np.random.default_rng(seed)
    info = pd.read_csv(resolve("mappings/dish_info.csv"), dtype=str, keep_default_na=False)

    sim = Simulator.build(cfg, calib, seed, full_cal, scenario)
    if scen.get("extra_festivals"):
        sim.p["extra_festivals"] = scen["extra_festivals"]
    menus, staples = historical_menus(cal, info, np.random.default_rng(seed + 1), s["swap_prob"])
    # scales are fitted on the menus as the mess served them, before any scenario
    base = Simulator.build(cfg, calib, seed, synth_calendar.build(), None)
    fit_menus = {k: v for k, v in menus.items() if k[0] >= "2026-04-01" or window == "apr_sep"}
    # the menu alone must not make meals vary more than the real meals do: keep its share of the
    # real day-to-day variance at or below synthetic_v3.menu_variance_share
    target = {(m, t): np.log1p(calib["levels"]["term"][m][t]["sd"] / calib["levels"]["term"][m][t]["mean"])
              for m in MEALS for t in ["plate_waste_kg", "leftover_kg"]}
    k = 1.0
    for _ in range(4):
        base.set_spread(k)
        base.fit_scales(fit_menus)
        spread = base.menu_spread(fit_menus)
        ratio = max(spread.loc[m, col] / (np.sqrt(s["menu_variance_share"]) * target[(m, t)])
                    for m in MEALS for col, t in [("pw", "plate_waste_kg"), ("lo", "leftover_kg")])
        if ratio <= 1.02:
            break
        k = k / ratio
    base.set_spread(k)
    base.fit_scales(fit_menus)
    sim.set_spread(k)
    for key in ["alpha", "beta", "leftover_rate", "noise_sd", "appetite"]:
        sim.p[key] = base.p[key]
    sim.p["staples"] = {m: sorted(v) for m, v in staples.items()}

    p = sim.p
    n = len(cal)
    per = p["persistence"]
    z_pw = ar_series(n, max(min(per["plate_waste_kg"]["lag1"], 0.95), 0), 0.0, rng)
    z_lo_raw = ar_series(n, max(per["leftover_kg"]["lag1"], 0), max(per["leftover_kg"]["lag7"], 0), rng)
    rho = p["resid_corr"]
    z_lo = rho * z_pw + np.sqrt(1 - rho ** 2) * z_lo_raw
    share_day = {t: min(max((per[t]["day_resid_sd"] / per[t]["meal_resid_sd"]) ** 2, 0.1), 0.9)
                 for t in ["plate_waste_kg", "leftover_kg"]}

    halls = list(p["halls"])
    cap = np.array([p["halls"][h] for h in halls], float)
    lo_mult = np.array([p["hall_leftover_mult"][h] for h in halls])
    ph_from = s["photos_from"]
    meals, prod, truth, campus, hall_rows, menu_rows, signal, status, plate_rows = [], [], [], [], [], [], [], [], []
    for i, r in enumerate(cal.itertuples()):
        for meal in MEALS:
            dishes = menus[(r.date, meal)]
            for d in dishes:
                menu_rows.append({"date": r.date, "meal": meal, "dish": d, "is_synthetic": True})
            e = sim.dish_expect(r.date, meal, dishes)
            H = sim.headcount(r.date, meal)
            Hr = H * float(_logn(rng, p["headcount_noise_sd"]))
            sd_pw = p["noise_sd"]["plate_waste_kg"][r.term][meal]
            sd_lo = p["noise_sd"]["leftover_kg"][r.term][meal]
            k_pw = np.sqrt(share_day["plate_waste_kg"])
            k_lo = np.sqrt(share_day["leftover_kg"])
            m_pw = np.exp(sd_pw * (k_pw * z_pw[i] + np.sqrt(1 - k_pw ** 2) * rng.normal()) - sd_pw ** 2 / 2)
            m_lo = np.exp(sd_lo * (k_lo * z_lo[i] + np.sqrt(1 - k_lo ** 2) * rng.normal()) - sd_lo ** 2 / 2)
            served = e["served"].values * (Hr / H) * _logn(rng, p["dish_noise_sd"]["served"], len(e))
            pw_d = e["plate_waste"].values * _logn(rng, 0.10, len(e))
            pw_d = pw_d / max(pw_d.sum(), 1e-9) * e["plate_waste"].sum() * m_pw
            lo_d = e["leftover"].values * m_lo * _logn(rng, p["dish_noise_sd"]["leftover"], len(e))
            for j, d in enumerate(e["dish"]):
                prod.append({"date": r.date, "meal": meal, "dish": d, "cooked_kg": round(served[j] + lo_d[j], 1),
                             "leftover_kg": round(lo_d[j], 1), "leftover_group": "", "note": "",
                             "is_synthetic": True})
                truth.append({"date": r.date, "meal": meal, "dish": d, "category": e["category"].iat[j],
                              "exp_served_kg": round(e["served"].iat[j], 2),
                              "exp_plate_waste_kg": round(e["plate_waste"].iat[j], 3),
                              "exp_leftover_kg": round(e["leftover"].iat[j], 3),
                              "true_plate_waste_kg": round(pw_d[j], 3), "is_synthetic": True})
            pw_tot, lo_tot = float(pw_d.sum()), float(np.round(lo_d, 1).sum())
            meals.append({"date": r.date, "meal": meal, "headcount": int(round(Hr)), "bin_kg": round(pw_tot, 1),
                          "special_day": r.special_day, "term": r.term, "is_synthetic": True})
            campus.append({"date": r.date, "meal": meal, "plate_waste_kg": round(pw_tot, 1),
                           "leftover_kg": round(lo_tot, 1), "headcount": int(round(Hr)), "n_halls": len(halls),
                           "term": r.term, "special_day": r.special_day, "segment": r.segment,
                           "is_synthetic": True})
            hshare = cap * _logn(rng, 0.03, len(cap))
            hshare /= hshare.sum()
            lshare = lo_mult * _logn(rng, 0.15, len(cap))
            lshare /= lshare.sum()
            for h, hs_, ls_ in zip(halls, hshare, lshare):
                hall_rows.append({"date": r.date, "meal": meal, "hall": h, "headcount": int(round(Hr * hs_)),
                                  "plate_waste_kg": round(pw_tot * hs_, 2), "leftover_kg": round(lo_tot * ls_, 2),
                                  "segment": r.segment, "is_synthetic": True})
            if r.date >= ph_from:
                sig = photo_rows(r.date, meal, e.assign(true_pw=pw_d), rng, s["photos_per_meal"])
                signal += sig
                status += photo_status_rows(r.date, meal, sig, s["photos_per_meal"])
            if plates:
                plate_rows.append(plate_block(r.date, meal, halls, Hr * hshare, pw_tot * hshare,
                                              e.assign(true_pw=pw_d), rng, s["plates_per_hall_meal"]))

    params = pd.DataFrame(p["dishes"]).assign(is_synthetic=True)
    used = {d for v in menus.values() for d in v}
    params["on_history_menu"] = params["dish"].isin(used)
    out = {"meals": pd.DataFrame(meals), "production": pd.DataFrame(prod), "menu": pd.DataFrame(menu_rows),
           "campus_meals": pd.DataFrame(campus), "hall_meals": pd.DataFrame(hall_rows),
           "plate_signal": pd.DataFrame(signal), "photo_status": pd.DataFrame(status),
           "TRUTH_dish_params": params, "TRUTH_dish_meals": pd.DataFrame(truth)}
    if plates:
        out["plates"] = pd.concat(plate_rows, ignore_index=True)
    return sim, out


def photo_rows(day, meal, e, rng, n_photos):
    """Per photo, per vision class: leftover share on the plate, from each dish's true plate waste."""
    th = e[e["vision_class"] != ""]
    by = th.groupby("vision_class")["true_pw"].sum()
    if by.sum() <= 0:
        return []
    classes = list(by.index)
    share = (by / by.sum()).values
    rows = []
    for k in range(n_photos):
        left = rng.beta(1.2, 6.0) * 0.5
        if left < 0.02:
            continue
        sh = rng.dirichlet(share * 20 + 0.05)
        pid = f"{day}_{meal}_{k:02d}"
        for c, x in zip(classes, sh):
            area = x * left
            rows.append({"date": day, "meal": meal, "photo_id": pid, "cls": c, "area_frac": round(area, 4),
                         "leftover_level": int(np.digitize(area, [0.01, 0.04, 0.08])),
                         "leftover_share": round(float(x), 4), "conf": round(float(rng.uniform(0.4, 0.95)), 2),
                         "model_version": f"SYNTHETIC_{VERSION}", "is_synthetic": True})
    return rows


def photo_status_rows(day, meal, sig, n_photos):
    have = {}
    for r in sig:
        have[r["photo_id"]] = have.get(r["photo_id"], 0) + 1
    out = []
    for k in range(n_photos):
        pid = f"{day}_{meal}_{k:02d}"
        n = have.get(pid, 0)
        out.append({"date": day, "meal": meal, "photo_id": pid, "status": "ok" if n else "empty",
                    "scale_ref": "thali", "n_classes": n, "model_version": f"SYNTHETIC_{VERSION}",
                    "is_synthetic": True})
    return out


def plate_block(day, meal, halls, heads, pw, e, rng, n):
    th = e[e["vision_class"] != ""]
    by = th.groupby("vision_class")["true_pw"].sum()
    classes = list(by.index)
    share = (by / max(by.sum(), 1e-9)).values
    rows = []
    for h, hc, kg in zip(halls, heads, pw):
        mean_g = 1000 * kg / max(hc, 1)
        tot = rng.gamma(1.5, mean_g / 1.5, n)
        split = rng.dirichlet(share * 15 + 0.05, n)
        block = pd.DataFrame(split * tot[:, None], columns=[f"g_{c}" for c in classes]).round(1)
        block.insert(0, "plate", np.arange(n))
        block.insert(0, "hall", h)
        block.insert(0, "meal", meal)
        block.insert(0, "date", day)
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def write(folder, sim, data, seed, window, scenario):
    folder = resolve(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        if name == "plates":
            df.to_parquet(folder / "plates.parquet", index=False)
        elif name == "TRUTH_dish_meals":
            df.to_csv(folder / f"{name}.csv.gz", index=False)
        else:
            df.to_csv(folder / f"{name}.csv", index=False)
    (folder / "sim_params.json").write_text(sim.to_json())
    (folder / "cleaning.yaml").write_text("# campus totals for 13 halls, so one dish can be far over 200 kg\n"
                                          "max_kg_per_dish: 5000\n")
    (folder / "README_SYNTHETIC.md").write_text(README.format(
        seed=seed, scen=f", scenario {scenario}" if scenario else "", window=window,
        start=data["meals"]["date"].min(), end=data["meals"]["date"].max()))
    return folder


def folder_name(prefix, seed, scenario=None):
    return f"data/synthetic/{prefix}_seed{seed}" + (f"_{scenario}" if scenario else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--window", default="apr_sep", choices=list(synth_calibrate.WINDOWS))
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--out-prefix", default="SYNTHETIC_v3")
    ap.add_argument("--plates", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    for seed in args.seeds or cfg["synthetic_v3"]["seeds"]:
        sim, data = generate(seed, args.window, args.scenario, cfg, args.plates)
        f = write(folder_name(args.out_prefix, seed, args.scenario), sim, data, seed, args.window, args.scenario)
        print(f"SYNTHETIC seed {seed}: {len(data['campus_meals'])} campus meals, {len(data['hall_meals'])} "
              f"hall-meals, {len(data['production'])} dish rows, {len(data['plate_signal'])} plate-signal rows"
              + (f", {len(data['plates'])} plates" if args.plates else "") + f" -> {f}")


if __name__ == "__main__":
    main()
