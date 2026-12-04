"""Is the SYNTHETIC data honest? Calibrate on real Apr-Jun, test on real Jul-Sep.

    python synth_validate.py                    # seeds from config, about 2 minutes a seed
    python synth_validate.py --seeds 7

Steps (nothing from Jul-Sep is used to build the generator that is tested):
    1. synth_calibrate.py --window apr_jun, then generate SYNTHETIC_v3cal_seed<N>
    2. distribution checks on Jul-Sep, per term x meal: means within 10%, KS test, weekday
       profile correlation, leftover category shares, lag-1 / lag-7 autocorrelation
    3. TSTR: train the campus forecaster on synthetic history only and test on real Jul-Sep,
       next to train-on-real (Apr-Jun) and real + synthetic back-cast
    4. a classifier that tries to tell real meal rows from synthetic ones (AUC near 0.5 = alike)
    5. continuity at 1 Oct on the final data (calibrated on Apr-Sep): synthetic early October vs
       real late September
    6. attendance sensitivity: grams of plate waste per diner if attendance is 20% lower or higher

Writes outputs/SYNTHETIC_v3_validation/: small aggregate CSVs and validation_report.md. Daily
real-vs-synthetic series for the app's charts go to series_daily.csv, which is gitignored.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import backtest
import models
import synth_calibrate
import synth_generate
from features import HEAD_NUMS, headcount_features
from utils import OUT_ROOT, load_config, resolve, wape

TARGETS = ["plate_waste_kg", "leftover_kg"]
CATS = ["meal", "weekday", "special_day"]
TEST = ("2026-07-01", "2026-09-30")


def real_meals():
    m = pd.read_csv(resolve("data/campus/waste_meals.csv"))
    m["weekday"] = pd.to_datetime(m["date"]).dt.day_name()
    return m


def syn_meals(prefix, seed):
    m = pd.read_csv(resolve(synth_generate.folder_name(prefix, seed)) / "campus_meals.csv")
    m["weekday"] = pd.to_datetime(m["date"]).dt.day_name()
    return m


def dist_checks(real, syn, seed):
    r = real[(real["date"] >= TEST[0]) & (real["date"] <= TEST[1])]
    s = syn[(syn["date"] >= TEST[0]) & (syn["date"] <= TEST[1])]
    rows = []
    for (term, meal), g in r.groupby(["term", "meal"]):
        h = s[(s["term"] == term) & (s["meal"] == meal)]
        if len(g) < 5 or len(h) < 5:
            continue
        for t in TARGETS:
            diff = h[t].mean() / g[t].mean() - 1
            rows.append({"seed": seed, "term": term, "meal": meal, "target": t, "n_real": len(g),
                         "real_mean": round(g[t].mean(), 2), "syn_mean": round(h[t].mean(), 2),
                         "mean_diff_pct": round(100 * diff, 1), "within_10pct": abs(diff) <= 0.10,
                         "real_sd": round(g[t].std(), 2), "syn_sd": round(h[t].std(), 2),
                         "ks_p": round(float(ks_2samp(g[t], h[t]).pvalue), 3)})
    out = pd.DataFrame(rows)
    # weekday profile, term days
    prof = []
    early = real[(real["date"] < "2026-07-01") & (real["term"] == "term")]
    for t in TARGETS:
        a = r[r["term"] == "term"].groupby("weekday")[t].mean()
        b = s[s["term"] == "term"].groupby("weekday")[t].mean()
        c = early.groupby("weekday")[t].mean()
        prof.append({"seed": seed, "check": f"weekday profile corr ({t})",
                     "value": f"{a.corr(b):.2f} (real Apr-Jun vs real Jul-Sep: {a.corr(c):.2f})",
                     "pass_if": "> 0.8, unless the real weekday shape is not stable either"})
        for lag in [1, 7]:
            ra = r[r["term"] == "term"].groupby("date")[t].sum()
            sa = s[s["term"] == "term"].groupby("date")[t].sum()
            prof.append({"seed": seed, "check": f"lag-{lag} autocorr ({t}) real vs syn",
                         "value": f"{ra.autocorr(lag):.2f} vs {sa.autocorr(lag):.2f}", "pass_if": "similar sign and size"})
    return out, pd.DataFrame(prof)


def category_share_check(prefix, seed, calib_test):
    t = pd.read_csv(resolve(synth_generate.folder_name(prefix, seed)) / "TRUTH_dish_meals.csv.gz")
    c = syn_meals(prefix, seed)[["date", "meal", "term"]]
    t = t.merge(c, on=["date", "meal"])
    t = t[(t["term"] == "term") & (t["date"] >= TEST[0]) & (t["date"] <= TEST[1])]
    by = t.groupby("category")["exp_leftover_kg"].sum()
    by = by / by.sum()
    real = pd.Series(calib_test["leftover_category_share_term"])
    early = pd.Series(synth_calibrate.load("apr_jun")["leftover_category_share_term"])
    both = pd.DataFrame({"real_share": real, "syn_share": by, "real_apr_jun_share": early}).fillna(0)
    both = both[(both["real_share"] > 0.01) | (both["syn_share"] > 0.01)]
    both["diff_points"] = (100 * (both["syn_share"] - both["real_share"])).round(1)
    both["within_2_points"] = both["diff_points"].abs() <= 2
    return both.round(3).reset_index().rename(columns={"index": "category"}).assign(seed=seed)


def jul_sep_shares():
    """Leftover category shares on real term days, Jul-Sep only (the test months)."""
    meals, items = synth_calibrate.load_real()
    cmap = pd.read_csv(resolve("mappings/category_map.csv"), keep_default_na=False)
    cmap = cmap[cmap["used_for_leftover_share"] == "yes"].set_index("caterer_item")["menu_category"]
    it = items[(items["date"] >= TEST[0]) & (items["reason"] == "Catering Guarantee") & items["item"].isin(cmap.index)]
    it = it.merge(meals[["date", "meal", "term"]], on=["date", "meal"])
    it = it[it["term"] == "term"]
    by = it.assign(c=it["item"].map(cmap)).groupby("c")["kg"].sum()
    return {"leftover_category_share_term": (by / by.sum()).round(4).to_dict()}


def features(meals, t):
    m = meals.copy()
    m["special_day"] = m["term"]
    return headcount_features(m[["date", "meal", "weekday", "special_day", t]], col=t)


def tstr(real, syn, seed, cfg):
    rows = []
    for t in TARGETS:
        rf = features(real, t)
        test = rf[(rf["date"] >= TEST[0]) & (rf["date"] <= TEST[1])]
        sets = {
            "train on real (Apr-Jun)": rf[rf["date"] < TEST[0]],
            "train on synthetic only (TSTR)": features(syn[syn["date"] < TEST[0]], t),
            "real + synthetic back-cast": pd.concat([features(syn[syn["date"] < "2026-04-01"], t),
                                                     rf[rf["date"] < TEST[0]]], ignore_index=True),
        }
        for name, train in sets.items():
            train = train[train["target"].notna()]
            for model in backtest.BASELINES + cfg["forecast"]["models"]:
                mdl = models.make(model, "headcount", CATS, HEAD_NUMS, seed=cfg["forecast"]["seed"]).fit(train, train["target"])
                p = mdl.predict(test)
                rows.append({"seed": seed, "target": t, "train_set": name, "model": model, "n_train": len(train),
                             "wape_real_jul_sep": round(wape(test["target"], p), 4),
                             "wape_real_term_days": round(wape(test.loc[test["special_day"] == "term", "target"],
                                                               p[(test["special_day"] == "term").values]), 4)})
    return pd.DataFrame(rows)


def classifier_auc(real, syn, seed):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    def table(m, label):
        m = m[(m["date"] >= "2026-04-01") & (m["date"] <= "2026-09-30")].sort_values(["meal", "date"]).copy()
        for t in TARGETS:
            m[f"{t}_lag1"] = m.groupby("meal")[t].shift(1)
        x = pd.get_dummies(m[["meal", "term", "weekday"]]).astype(float)
        x = pd.concat([x, m[TARGETS + [f"{t}_lag1" for t in TARGETS]]], axis=1).fillna(0)
        return x.assign(y=label)

    both = pd.concat([table(real, 0), table(syn, 1)], ignore_index=True).fillna(0)
    y = both.pop("y")
    auc = cross_val_score(GradientBoostingClassifier(random_state=seed), both, y, cv=5, scoring="roc_auc")
    return {"seed": seed, "auc_mean": round(float(auc.mean()), 3), "auc_sd": round(float(auc.std()), 3),
            "rows_real": int((y == 0).sum()), "rows_syn": int((y == 1).sum())}


def continuity(real, final):
    rows = []
    r = real[(real["date"] >= "2026-09-17") & (real["date"] <= "2026-09-30")]
    s = final[(final["date"] >= "2026-10-01") & (final["date"] <= "2026-10-14")]
    for meal in ["breakfast", "lunch", "dinner"]:
        for t in TARGETS:
            a, b = r.loc[r["meal"] == meal, t].mean(), s.loc[s["meal"] == meal, t].mean()
            rows.append({"meal": meal, "target": t, "real_17_30_sep": round(a, 1), "syn_1_14_oct": round(b, 1),
                         "jump_pct": round(100 * (b / a - 1), 1)})
    return pd.DataFrame(rows)


def sensitivity(cfg, calib):
    s = cfg["synthetic_v3"]
    cap = sum(s["halls"].values())
    rows = []
    for k in [0.8, 1.0, 1.2]:
        for meal, a in s["attendance_term"].items():
            diners = cap * a * k
            pw = calib["levels"]["term"][meal]["plate_waste_kg"]["mean"]
            lo = calib["levels"]["term"][meal]["leftover_kg"]["mean"]
            rows.append({"attendance_x": k, "meal": meal, "diners": int(diners),
                         "plate_waste_g_per_diner": round(1000 * pw / diners, 1),
                         "pot_leftover_g_per_diner": round(1000 * lo / diners, 1)})
    return pd.DataFrame(rows)


def run(seeds, regenerate=True):
    cfg = load_config()
    out = OUT_ROOT / "outputs" / "SYNTHETIC_v3_validation"
    out.mkdir(parents=True, exist_ok=True)
    calib_jun = synth_calibrate.calibrate("apr_jun")
    resolve("calibration").mkdir(exist_ok=True)
    import json
    (resolve("calibration") / "calibration_apr_jun.json").write_text(json.dumps(calib_jun, indent=2))
    calib_test = jul_sep_shares()
    real = real_meals()
    dist, prof, shares, ts, aucs = [], [], [], [], []
    for seed in seeds:
        if regenerate or not resolve(synth_generate.folder_name("SYNTHETIC_v3cal", seed)).exists():
            sim, data = synth_generate.generate(seed, "apr_jun", None, cfg)
            synth_generate.write(synth_generate.folder_name("SYNTHETIC_v3cal", seed), sim, data, seed, "apr_jun", None)
        syn = syn_meals("SYNTHETIC_v3cal", seed)
        a, b = dist_checks(real, syn, seed)
        dist.append(a)
        prof.append(b)
        shares.append(category_share_check("SYNTHETIC_v3cal", seed, calib_test))
        ts.append(tstr(real, syn, seed, cfg))
        aucs.append(classifier_auc(real, syn, seed))
        print(f"seed {seed} done")
    dist, prof, shares, ts = pd.concat(dist), pd.concat(prof), pd.concat(shares), pd.concat(ts)
    aucs = pd.DataFrame(aucs)
    final_folder = resolve(synth_generate.folder_name("SYNTHETIC_v3", seeds[0]))
    cont = continuity(real, syn_meals("SYNTHETIC_v3", seeds[0])) if final_folder.exists() else pd.DataFrame()
    sens = sensitivity(cfg, synth_calibrate.load("apr_sep"))
    for name, df in [("dist_checks", dist), ("profile_checks", prof), ("category_shares", shares), ("tstr", ts),
                     ("classifier_auc", aucs), ("continuity", cont), ("attendance_sensitivity", sens)]:
        df.to_csv(out / f"{name}.csv", index=False)
    # daily series for the charts (real rows: kept local, gitignored)
    syn = syn_meals("SYNTHETIC_v3", seeds[0]) if final_folder.exists() else syn_meals("SYNTHETIC_v3cal", seeds[0])
    rd = real.groupby("date")[TARGETS].sum().add_prefix("real_")
    sd = syn.groupby("date")[TARGETS].sum().add_prefix("syn_")
    rd.join(sd, how="outer").reset_index().to_csv(out / "series_daily.csv", index=False)
    write_report(out, dist, prof, shares, ts, aucs, cont, sens, seeds)
    return out


def write_report(out, dist, prof, shares, ts, aucs, cont, sens, seeds):
    term = dist[dist["term"] == "term"]
    summ = dist.groupby(["term", "meal", "target"]).agg(real_mean=("real_mean", "first"), syn_mean=("syn_mean", "mean"),
                                                        mean_diff_pct=("mean_diff_pct", "mean"),
                                                        ks_p=("ks_p", "median")).round(2).reset_index()
    best = ts.groupby(["target", "train_set", "model"])["wape_real_jul_sep"].mean().reset_index()
    pick = best.loc[best.groupby(["target", "train_set"])["wape_real_jul_sep"].idxmin()]
    same = best[best["model"].isin(["xgboost", "baseline_mean"])].pivot_table(
        index=["target", "model"], columns="train_set", values="wape_real_jul_sep").round(3).reset_index()
    sh = shares.groupby("category")[["real_share", "syn_share", "diff_points", "real_apr_jun_share"]].mean().round(3).reset_index()
    text = f"""**SYNTHETIC validation. Generator calibrated on real Apr-Jun 2026 only, tested on real Jul-Sep 2026.**

# Is the synthetic data honest? ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}: {', '.join(map(str, seeds))})

## 1. Means and spread on real Jul-Sep (term days pass if within 10%)
Term-day means within 10%: {int(term['within_10pct'].sum())} of {len(term)} checks.
{summ.to_markdown(index=False)}

## 2. Shape
{prof.groupby('check')['value'].first().reset_index().to_markdown(index=False)}

Leftover category shares, term days Jul-Sep (pass if within 2 points). real_apr_jun_share is what
the generator was calibrated to: the real split itself moved after hall-wise logging began in late August.
{sh.to_markdown(index=False)}

## 3. Train on synthetic, test on real (WAPE on real Jul-Sep, lower is better)
Best model per training set:
{pick.round(3).to_markdown(index=False)}

Same model, three training sets:
{same.to_markdown(index=False)}

## 4. Can a classifier tell real from synthetic? (AUC 0.5 = no, 1.0 = always)
{aucs.to_markdown(index=False)}

## 5. Continuity at 1 October (final data, calibrated on Apr-Sep)
{cont.to_markdown(index=False) if len(cont) else 'final data not generated yet'}

## 6. Attendance assumption: what it implies per diner
{sens.to_markdown(index=False)}

## What cannot be validated
The dish layer (which dish is popular or wasted), headcount, cooked kg, the back-cast years and the
whole of October and November are assumptions until real data arrives. Only campus plate waste and
pot leftover per meal, the hall spread of leftovers and the leftover category split are checked.
"""
    (out / "validation_report.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--no-regenerate", action="store_true")
    args = ap.parse_args()
    out = run(args.seeds or load_config()["synthetic_v3"]["seeds"], not args.no_regenerate)
    print(f"report: {out / 'validation_report.md'}")


if __name__ == "__main__":
    main()
