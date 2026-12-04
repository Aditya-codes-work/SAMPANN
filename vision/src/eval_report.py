"""Per-class and ablation tables from the test_metrics.json files the Colab
notebook writes (one per setup and seed).

Each json has: setup (web_only or web_mess), seed, mask_mAP50, mask_mAP50_95,
per_class {cls: {mask_mAP50, mask_mAP50_95}}, test_instances {cls: n}.

    python src/eval_report.py --runs /content/drive/MyDrive/sampann_vision/runs --out outputs/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def count_instances(labels_dir: Path, names: list[str]) -> dict[str, int]:
    counts = {n: 0 for n in names}
    for f in Path(labels_dir).glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                counts[names[int(line.split()[0])]] += 1
    return counts


def metrics_from_val(r, names: list[str]) -> dict:
    """r is what YOLO(...).val(split='test') returns. Only classes with test labels
    get a per-class score (Ultralytics fills the others with the overall mean)."""
    per_class = {}
    for k, c in enumerate(r.seg.ap_class_index):
        per_class[names[int(c)]] = {"mask_mAP50": float(r.seg.ap50[k]), "mask_mAP50_95": float(r.seg.ap[k])}
    return {
        "mask_mAP50": float(r.seg.map50),
        "mask_mAP50_95": float(r.seg.map),
        "box_mAP50": float(r.box.map50),
        "box_mAP50_95": float(r.box.map),
        "per_class": per_class,
    }


def load_runs(runs_dir: Path) -> list[dict]:
    runs = []
    for f in sorted(runs_dir.rglob("test_metrics.json")):
        d = json.loads(f.read_text())
        if "setup" in d and "seed" in d:
            runs.append(d)
    return runs


def spread(values: list[float]) -> dict:
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n_seeds": len(values)}


def add_food_only(r: dict, skip=("thali",)) -> None:
    # web-only training has no thali labels, so the fair comparison is over food classes only
    for m in ("mask_mAP50", "mask_mAP50_95"):
        vals = [v[m] for c, v in r["per_class"].items() if c not in skip]
        r["food_" + m] = sum(vals) / len(vals) if vals else float("nan")


def build_tables(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    by_setup = defaultdict(list)
    for r in runs:
        add_food_only(r)
        by_setup[r["setup"]].append(r)

    ablation = []
    for setup, rs in sorted(by_setup.items()):
        for metric in ("food_mask_mAP50", "food_mask_mAP50_95", "mask_mAP50", "mask_mAP50_95"):
            ablation.append({"setup": setup, "metric": metric, **spread([r[metric] for r in rs]),
                             "seeds": " ".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"]))})

    per_class = []
    for setup, rs in sorted(by_setup.items()):
        classes = sorted({c for r in rs for c in r.get("test_instances", {})} |
                         {c for r in rs for c in r["per_class"]})
        for c in classes:
            n = rs[0].get("test_instances", {}).get(c, "")
            vals50 = [r["per_class"][c]["mask_mAP50"] for r in rs if c in r["per_class"]]
            vals = [r["per_class"][c]["mask_mAP50_95"] for r in rs if c in r["per_class"]]
            row = {"setup": setup, "cls": c, "test_instances": n}
            if vals:
                s50, s = spread(vals50), spread(vals)
                row.update({"mAP50_mean": s50["mean"], "mAP50_min": s50["min"], "mAP50_max": s50["max"],
                            "mAP50_95_mean": s["mean"], "mAP50_95_min": s["min"], "mAP50_95_max": s["max"],
                            "n_seeds": s["n_seeds"]})
            per_class.append(row)
    return ablation, per_class


def f3(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def report_md(ablation: list[dict], per_class: list[dict], synthetic: bool) -> str:
    lines = ["# Vision evaluation (held-out mess days)", ""]
    if synthetic:
        lines += ["**SYNTHETIC: made-up numbers to test the code only.**", ""]
    seeds = {r["n_seeds"] for r in ablation}
    if seeds and min(seeds) < 3:
        lines += [f"Only {min(seeds)} seed(s) for some setups; the plan is 3.", ""]
    lines += ["## Ablation", "",
              "food_ metrics average the food classes only, so they are the fair web_only vs web_mess "
              "comparison. The plain ones include thali, which web_only never saw.", "", "| setup | metric | mean | min | max | seeds |", "|---|---|---|---|---|---|"]
    for r in ablation:
        lines.append(f"| {r['setup']} | {r['metric']} | {f3(r['mean'])} | {f3(r['min'])} | {f3(r['max'])} | {r['seeds']} |")
    lines += ["", "## Per class (mask mAP)", "",
              "| setup | class | test instances | mAP50 mean [min-max] | mAP50-95 mean [min-max] |",
              "|---|---|---|---|---|"]
    for r in per_class:
        if "mAP50_mean" in r:
            a = f"{f3(r['mAP50_mean'])} [{f3(r['mAP50_min'])}-{f3(r['mAP50_max'])}]"
            b = f"{f3(r['mAP50_95_mean'])} [{f3(r['mAP50_95_min'])}-{f3(r['mAP50_95_max'])}]"
        else:
            a = b = "no test examples"
        lines.append(f"| {r['setup']} | {r['cls']} | {r['test_instances']} | {a} | {b} |")
    small = [r for r in per_class if isinstance(r["test_instances"], int) and 0 < r["test_instances"] < 30]
    if small:
        lines += ["", "Classes with under 30 test instances have unreliable scores: "
                  + ", ".join(sorted({r["cls"] for r in small}))]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=Path, help="folder searched for test_metrics.json")
    ap.add_argument("--out", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--synthetic", action="store_true", help="label the report SYNTHETIC")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        sys.exit(f"no test_metrics.json with setup and seed under {args.runs}")
    ablation, per_class = build_tables(runs)
    synthetic = args.synthetic or any(r.get("synthetic") for r in runs)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "ablation.csv", ablation)
    write_csv(args.out / "per_class.csv", per_class)
    md = report_md(ablation, per_class, synthetic)
    (args.out / "eval_report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
