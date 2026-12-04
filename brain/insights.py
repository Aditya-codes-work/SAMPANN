"""Waste insights: bin split both ways, flags, and SHAP explanations.

    python insights.py --data data/real

Needs retrain.py to have run first (it uses the saved models and backtest predictions).
Writes to outputs/<run>/:
    bin_rates.csv            register-only bin rate per dish
    bin_register_only.csv    register-only bin kg per dish per meal
    bin_vision.csv           vision-assisted bin kg per class per meal (if plate_signal.csv exists)
    bin_side_by_side.csv     both per meal and class
    bin_agreement.csv        how close the two are, per class
    dish_flags.csv           all flags
    shap_global.csv          which features move the demand forecast most
    shap_flagged.csv         why each flagged dish's last forecast came out as it did
    insights_report.md
SYNTHETIC runs also write SYNTHETIC_bin_vs_truth.csv and SYNTHETIC_planted_check.csv.
"""
import argparse
import json

import numpy as np
import pandas as pd

import bin_split
import flags
from clean_data import load_and_clean
from utils import banner, load_config, norm, out_dir
from features import demand_features
from plan_day import load_models


def shap_tables(bundle, df, flagged):
    model = bundle["models"]["explain"]
    rows = df[df["target"].notna()]
    contrib, _ = model.shap_values(rows)
    glob = (contrib.abs().mean() * 1000).sort_values(ascending=False).round(2)
    glob = glob.rename("mean_abs_effect_g_per_head").reset_index().rename(columns={"index": "feature"})
    out = []
    for r in flagged.itertuples():
        if not r.meal:
            continue
        g = rows[(rows["dish"] == r.dish) & (rows["meal"] == r.meal)]
        if g.empty:
            continue
        last = g.tail(1)
        c, base = model.shap_values(last)
        # dish, category and meal just say "this is dal"; the other features say why today differs
        c = c.iloc[0].drop(["dish", "category", "meal"]).sort_values(key=np.abs, ascending=False).head(3)
        parts = []
        for feat, v in c.items():
            val = last[feat].iloc[0]
            val = f"{val:.3f}" if isinstance(val, float) else str(val)
            parts.append(f"{feat}={val} {'raised' if v > 0 else 'lowered'} it by {abs(v) * 1000:.1f} g/head")
        out.append({"dish": r.dish, "meal": r.meal, "flag": r.flag, "date": last["date"].iloc[0],
                    "explanation": "; ".join(parts)})
    return glob, pd.DataFrame(out)


def run(data_dir, cfg=None):
    cfg = cfg or load_config()
    d = load_and_clean(data_dir, cfg)
    syn = d["synthetic"]
    out = out_dir(data_dir, syn)
    prod, meals = d["production"], d["meals"]

    rates, reg_long = bin_split.register_only(prod, meals, cfg)
    vis = bin_split.vision_assisted(prod, meals, d["signal"], cfg, d["photo_status"])
    sbs = bin_split.side_by_side(reg_long, vis)
    agree = bin_split.agreement(sbs)
    for name, t in [("bin_rates", rates), ("bin_register_only", reg_long), ("bin_vision", vis),
                    ("bin_side_by_side", sbs), ("bin_agreement", agree)]:
        if not t.empty:
            t.assign(is_synthetic=syn).to_csv(out / f"{name}.csv", index=False)

    champ = json.loads((out_dir(data_dir, syn, "models") / "champion.json").read_text())
    preds = pd.read_csv(out / "backtest_demand_predictions.csv")
    preds = preds[preds["model"] == champ["demand"]["model"]]
    fl = flags.all_flags(preds, prod, rates, vis, cfg, syn)
    fl.to_csv(out / "dish_flags.csv", index=False)

    bundle = load_models(data_dir, syn)
    df = demand_features(prod, cfg["forecast"]["pop_window"])
    glob, why = shap_tables(bundle, df, fl)
    glob.to_csv(out / "shap_global.csv", index=False)
    why.to_csv(out / "shap_flagged.csv", index=False)

    truth_text = ""
    truth_file = d["data_dir"] / "TRUTH_dish_meals.csv"
    if syn and truth_file.exists() and not sbs.empty:
        dish_class = dict(zip(prod["dish"], prod["vision_class"]))
        score = bin_split.score_against_truth(sbs, pd.read_csv(truth_file), dish_class)
        score.to_csv(out / "SYNTHETIC_bin_vs_truth.csv", index=False)
        truth_text += "\n## SYNTHETIC: both bin splits against the generator's true values\n"
        truth_text += score.to_markdown(index=False) + "\n"
        params = pd.read_csv(d["data_dir"] / "TRUTH_dish_params.csv")
        check = planted_check(params, rates, fl)
        check.to_csv(out / "SYNTHETIC_planted_check.csv", index=False)
        truth_text += "\n## SYNTHETIC: were the planted dishes found?\n" + check.to_markdown(index=False) + "\n"

    write_report(out, syn, rates, agree, fl, glob, truth_text)
    print(f"{len(fl)} flags. Report: {out / 'insights_report.md'}")
    return fl


def planted_check(params, rates, fl):
    rows = []
    rank = {d: i + 1 for i, d in enumerate(rates["dish"])} if not rates.empty else {}
    flagged = set(fl["dish"])
    for r in params[params["planted_high_bin"] | params["planted_drop"]].itertuples():
        what = "high bin rate" if r.planted_high_bin else "demand drop in last month"
        f = fl[fl["dish"].map(norm) == norm(r.dish)]
        rows.append({"dish": r.dish, "planted": what, "rank_by_bin_rate": rank.get(r.dish, np.nan),
                     "flags": "; ".join(sorted(set(f["flag"]))) if r.dish in flagged else "none",
                     "is_synthetic": True})
    return pd.DataFrame(rows)


def write_report(out, syn, rates, agree, fl, glob, truth_text):
    text = banner(syn) + "# Waste insights\n\n## Flags\n"
    if fl.empty:
        text += "No flags.\n"
    else:
        text += fl.groupby("flag").size().rename("count").reset_index().to_markdown(index=False) + "\n"
    text += "\n## Highest bin rates (register only, top 10)\n"
    if rates.empty:
        text += "Not enough meals with served kg and bin kg.\n"
    else:
        cols = ["dish", "category", "bin_rate", "n_meals", "inseparable_group", "low_data"]
        text += rates[cols].head(10).to_markdown(index=False) + "\n"
    text += "\n## Register-only vs vision-assisted, per class\n"
    text += (agree.to_markdown(index=False) if not agree.empty else "No plate_signal.csv yet.") + "\n"
    text += "\n## What moves the demand forecast most (SHAP, LightGBM)\n"
    text += glob.head(8).to_markdown(index=False) + "\n"
    text += truth_text
    (out / "insights_report.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    args = ap.parse_args()
    run(args.data)


if __name__ == "__main__":
    main()
