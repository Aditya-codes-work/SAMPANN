"""Rebuild the paper's tables and figures from the saved outputs (no retraining).

    python paper_tables.py --data data/real

Writes outputs/<run>/paper/. Every table and figure title from a synthetic run says SYNTHETIC.
Numbers are means over the backtest months, with the spread across months (sd).
"""
import argparse
from pathlib import Path

import pandas as pd

from utils import banner, out_dir, resolve


def mean_sd(df, by, cols):
    g = df.groupby(by)[cols]
    m, s = g.mean(), g.std()
    out = pd.DataFrame(index=m.index)
    for c in cols:
        out[c] = [f"{a:.4f} ± {b:.4f}" if pd.notna(b) else f"{a:.4f}" for a, b in zip(m[c], s[c])]
    return out.loc[m[cols[0]].sort_values().index].reset_index()


def save(table, folder, name, title, syn):
    table.to_csv(folder / f"{name}.csv", index=False)
    (folder / f"{name}.md").write_text(banner(syn) + f"### {title}\n\n" + table.to_markdown(index=False) + "\n")


def figures(src, folder, syn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = "SYNTHETIC - " if syn else ""
    made = []
    f = src / "backtest_demand.csv"
    if f.exists():
        t = pd.read_csv(f).pivot_table(index="fold", columns="model", values="wape")
        ax = t.plot(marker="o", figsize=(7, 4))
        ax.set_title(tag + "Demand forecast WAPE by test month")
        ax.set_ylabel("WAPE (served kg)")
        plt.tight_layout()
        plt.savefig(folder / "fig1_demand_wape.png", dpi=150)
        plt.close()
        made.append("fig1_demand_wape.png")
    f = src / "backtest_quantiles.csv"
    if f.exists():
        q = pd.read_csv(f).groupby(["method", "quantile"])["coverage"].mean().unstack(0)
        ax = q.plot(marker="o", figsize=(5, 4))
        ax.plot(q.index, q.index, "k--", label="ideal")
        ax.set_title(tag + "Coverage of cook-kg ranges")
        ax.set_xlabel("quantile")
        ax.set_ylabel("share of meals at or below")
        ax.legend()
        plt.tight_layout()
        plt.savefig(folder / "fig2_coverage.png", dpi=150)
        plt.close()
        made.append("fig2_coverage.png")
    f = src / "bin_rates.csv"
    if f.exists():
        r = pd.read_csv(f)
        r = r[~r["low_data"]].head(15).iloc[::-1]
        plt.figure(figsize=(6, 5))
        plt.barh(r["dish"], r["bin_rate"])
        plt.title(tag + "Highest bin rates (register only)")
        plt.xlabel("share of served kg that ends up in the bin")
        plt.tight_layout()
        plt.savefig(folder / "fig3_bin_rates.png", dpi=150)
        plt.close()
        made.append("fig3_bin_rates.png")
    f = src / "bin_side_by_side.csv"
    if f.exists():
        b = pd.read_csv(f)
        plt.figure(figsize=(5, 5))
        plt.scatter(b["bin_kg_register_only"], b["bin_kg_vision"], s=8, alpha=0.5)
        top = max(b["bin_kg_register_only"].max(), b["bin_kg_vision"].max())
        plt.plot([0, top], [0, top], "k--")
        plt.title(tag + "Bin kg per class: register only vs vision")
        plt.xlabel("register only (kg)")
        plt.ylabel("vision assisted (kg)")
        plt.tight_layout()
        plt.savefig(folder / "fig4_bin_side_by_side.png", dpi=150)
        plt.close()
        made.append("fig4_bin_side_by_side.png")
    return made


def build(data_dir):
    data_dir = resolve(data_dir)
    syn = "SYNTHETIC" in data_dir.name.upper()
    for f in [data_dir / "meals.csv"]:
        if f.exists():
            syn = syn or pd.read_csv(f).get("is_synthetic", pd.Series([False])).astype(str).str.lower().eq("true").any()
    src = out_dir(data_dir, syn)
    folder = src / "paper"
    folder.mkdir(exist_ok=True)
    tag = "SYNTHETIC: " if syn else ""
    done = []
    if (src / "backtest_headcount.csv").exists():
        save(mean_sd(pd.read_csv(src / "backtest_headcount.csv"), "model", ["wape", "mae"]), folder,
             "table1_headcount", tag + "Headcount forecast, rolling-origin backtest", syn)
        done.append("table1_headcount")
    if (src / "backtest_demand.csv").exists():
        save(mean_sd(pd.read_csv(src / "backtest_demand.csv"), "model", ["wape", "mae_kg", "mae_g_per_head"]),
             folder, "table2_demand", tag + "Demand forecast (served kg per head), rolling-origin backtest", syn)
        done.append("table2_demand")
    if (src / "backtest_quantiles.csv").exists():
        q = pd.read_csv(src / "backtest_quantiles.csv")
        t = q.groupby(["method", "quantile"])[["pinball_kg", "coverage"]].mean().round(4).reset_index()
        save(t, folder, "table3_ranges", tag + "Cook-kg ranges: pinball loss and coverage", syn)
        done.append("table3_ranges")
    parts = []
    for name in ["bin_agreement.csv", "SYNTHETIC_bin_vs_truth.csv"]:
        if (src / name).exists():
            parts.append(pd.read_csv(src / name))
    if parts:
        save(parts[0], folder, "table4_bin_split", tag + "Bin split: register only vs vision assisted", syn)
        done.append("table4_bin_split")
        if len(parts) > 1:
            save(parts[1], folder, "table4b_bin_vs_truth", "SYNTHETIC: bin split error against generator truth", True)
    if (src / "dish_flags.csv").exists():
        fl = pd.read_csv(src / "dish_flags.csv")
        save(fl.groupby("flag").size().rename("dishes").reset_index(), folder, "table5_flags", tag + "Flags", syn)
        done.append("table5_flags")
    menus = sorted(src.glob("menu_summary_*.csv"))
    if menus:
        save(pd.read_csv(menus[-1]), folder, "table6_menu", tag + "Menu draft, model-estimated waste per head (g)", syn)
        done.append("table6_menu")
    done += figures(src, folder, syn)
    print(f"wrote {len(done)} tables/figures to {folder}")
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    args = ap.parse_args()
    build(args.data)


if __name__ == "__main__":
    main()
