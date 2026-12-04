"""Check that the vision leftover signal tracks real leftovers, using a small
weighed audit.

Audit sheet columns: date, meal, photo_id, weight_g, and optionally thali_g.
weight_g is the whole after plate on the scale, thali included. If thali_g is
blank, --thali-g (average weight of an empty steel thali) is used.

For each audited photo, vision gives total leftover area (sum of area_frac) and the
sum of leftover levels. We report rank agreement (Spearman, with a bootstrap 95%
interval), Pearson, and how often "clean plate" agrees. This is a check that the
signal moves with real waste, not a grams calibration.

    python src/audit_check.py --audit data/audit_sheet.csv --signal outputs/signal --thali-g 410 --out outputs/audit
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

JOIN_COLUMNS = ["date", "meal", "photo_id", "leftover_g", "scale_ref", "total_area", "level_sum", "n_classes"]


def ranks(x: np.ndarray) -> np.ndarray:
    # average rank for ties
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        idx = x == v
        if idx.sum() > 1:
            r[idx] = r[idx].mean()
    return r


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(ranks(x), ranks(y))


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        v = spearman(x[i], y[i])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def join(audit: list[dict], status: list[dict], signal: list[dict], thali_g: float | None):
    st = {r["photo_id"]: r for r in status}
    area, levels = {}, {}
    for r in signal:
        area[r["photo_id"]] = area.get(r["photo_id"], 0.0) + float(r["area_frac"])
        if r["leftover_level"] != "":
            levels[r["photo_id"]] = levels.get(r["photo_id"], 0) + int(r["leftover_level"])
    rows, problems = [], []
    for a in audit:
        pid = Path(a["photo_id"]).stem
        s = st.get(pid)
        if s is None:
            problems.append(f"{pid}: not in photo_status.csv (photo not run through leftover_signal?)")
            continue
        if s["status"] == "failed":
            problems.append(f"{pid}: vision failed on this photo")
            continue
        tg = a.get("thali_g", "").strip()
        tg = float(tg) if tg else thali_g
        if tg is None:
            problems.append(f"{pid}: no thali_g and no --thali-g given")
            continue
        rows.append({"date": a["date"], "meal": a["meal"], "photo_id": pid,
                     "leftover_g": round(float(a["weight_g"]) - tg, 1), "scale_ref": s["scale_ref"],
                     "total_area": round(area.get(pid, 0.0), 6),
                     "level_sum": levels.get(pid, "") if s["status"] == "ok" else 0,
                     "n_classes": s["n_classes"]})
    return rows, problems


def agreement(rows: list[dict], zero_g: float = 10.0, seed: int = 0) -> dict:
    g = np.array([r["leftover_g"] for r in rows], dtype=float)
    a = np.array([r["total_area"] for r in rows], dtype=float)
    out = {"n": len(rows)}
    if len(rows) >= 3:
        out["spearman_area_vs_g"] = spearman(a, g)
        out["spearman_ci95"] = bootstrap_ci(a, g, seed=seed)
        out["pearson_area_vs_g"] = pearson(a, g)
        lv = [(r["level_sum"], r["leftover_g"]) for r in rows if r["level_sum"] != ""]
        if len(lv) >= 3:
            x, y = np.array(lv, dtype=float).T
            out["spearman_levels_vs_g"] = spearman(x, y)
            out["n_with_levels"] = len(lv)
    clean_scale = g < zero_g
    clean_vision = a == 0
    out["clean_plate_table"] = {
        "both_clean": int((clean_scale & clean_vision).sum()),
        "scale_clean_vision_not": int((clean_scale & ~clean_vision).sum()),
        "vision_clean_scale_not": int((~clean_scale & clean_vision).sum()),
        "both_not_clean": int((~clean_scale & ~clean_vision).sum()),
    }
    out["negative_leftover_g"] = int((g < 0).sum())
    return out


def fmt(v) -> str:
    if isinstance(v, float):
        return "n/a" if np.isnan(v) else f"{v:.3f}"
    if isinstance(v, tuple):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    return str(v)


def report_md(results: dict[str, dict], problems: list[str], synthetic: bool) -> str:
    lines = ["# Vision audit check", ""]
    if synthetic:
        lines += ["**SYNTHETIC data: these numbers only show the code runs.**", ""]
    lines += ["| group | n | Spearman area vs g | 95% CI | Pearson | Spearman levels vs g |",
              "|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['n']} | {fmt(r.get('spearman_area_vs_g', float('nan')))} | "
                     f"{fmt(r.get('spearman_ci95', (float('nan'), float('nan'))))} | "
                     f"{fmt(r.get('pearson_area_vs_g', float('nan')))} | "
                     f"{fmt(r.get('spearman_levels_vs_g', float('nan')))} |")
    t = results["all"]["clean_plate_table"]
    lines += ["", "Clean plate (under the zero threshold on the scale) vs nothing found by vision:", "",
              f"- both clean: {t['both_clean']}", f"- scale clean, vision found food: {t['scale_clean_vision_not']}",
              f"- vision clean, scale has food: {t['vision_clean_scale_not']}",
              f"- both have food: {t['both_not_clean']}", ""]
    if results["all"]["n"] < 20:
        lines += ["Fewer than 20 plates: the interval is wide, don't draw conclusions yet.", ""]
    if results["all"]["negative_leftover_g"]:
        lines += [f"{results['all']['negative_leftover_g']} plates weigh less than the thali weight: "
                  "check thali_g or the scale.", ""]
    if problems:
        lines += ["Skipped:", ""] + [f"- {p}" for p in problems] + [""]
    return "\n".join(lines)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", required=True, type=Path, help="audit sheet csv")
    ap.add_argument("--signal", required=True, type=Path, help="folder with plate_signal.csv and photo_status.csv")
    ap.add_argument("--thali-g", type=float, default=None, help="empty thali weight in grams")
    ap.add_argument("--zero-g", type=float, default=10.0, help="leftover under this many grams counts as clean")
    ap.add_argument("--out", type=Path, default=Path("outputs/audit"))
    ap.add_argument("--synthetic", action="store_true", help="label the report SYNTHETIC")
    args = ap.parse_args()

    audit = read_csv(args.audit)
    need = {"date", "meal", "photo_id", "weight_g"} - set(audit[0] if audit else {})
    if need:
        sys.exit(f"audit sheet is missing columns {sorted(need)}")
    rows, problems = join(audit, read_csv(args.signal / "photo_status.csv"),
                          read_csv(args.signal / "plate_signal.csv"), args.thali_g)
    if len(rows) < 3:
        sys.exit(f"only {len(rows)} usable plates; need at least 3. Problems: {problems}")

    results = {"all": agreement(rows, args.zero_g)}
    for s in ("thali", "image"):
        sub = [r for r in rows if r["scale_ref"] == s]
        if len(sub) >= 3:
            results[f"scale_ref={s}"] = agreement(sub, args.zero_g)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "audit_joined.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JOIN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    md = report_md(results, problems, args.synthetic)
    (args.out / "audit_report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
