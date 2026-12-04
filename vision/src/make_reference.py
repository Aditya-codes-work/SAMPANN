"""Build the normal serving area table that leftover_signal.py uses for leftover_level.

The normal serving area of a class is the median area_before of that class in
before photos, taken from measure_pairs.py output. It is done separately for
scale_ref thali and image, because the two are not comparable. Pairs from the
easy hand-held photos and from the fixed camera frame the plate differently, so
rebuild this table when the camera setup changes.

    python src/make_reference.py --measurements outputs/plate_measurements.csv \
        --pairs outputs/pairs_processed.csv --out config/serving_reference.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REF_COLUMNS = ["cls", "scale_ref", "normal_area", "n_plates", "source"]


def build_reference(measure_rows: list[dict], pair_rows: list[dict], min_n: int = 10,
                    skip_low_conf: bool = True) -> tuple[list[dict], list[str]]:
    pairs = {r["pair_id"]: r for r in pair_rows if r["status"] == "ok"}
    areas = defaultdict(list)
    synthetic = False
    n_low = 0
    for r in measure_rows:
        p = pairs.get(r["pair_id"])
        if p is None or not r["area_before"] or float(r["area_before"]) <= 0:
            continue
        if skip_low_conf and r["qc_flag"] == "low_conf":
            n_low += 1
            continue
        areas[(r["visual_class"], p["scale_ref"])].append(float(r["area_before"]))
        synthetic = synthetic or r.get("is_synthetic", "false") == "true"

    rows, warnings = [], []
    if n_low:
        warnings.append(f"{n_low} class rows left out because qc_flag = low_conf")
    source = "SYNTHETIC median area_before" if synthetic else "median area_before"
    for (c, s), v in sorted(areas.items()):
        if len(v) < min_n:
            warnings.append(f"{c} ({s}): only {len(v)} plates, value is rough")
        rows.append({"cls": c, "scale_ref": s, "normal_area": round(statistics.median(v), 6),
                     "n_plates": len(v), "source": source})
    return rows, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measurements", required=True, type=Path, help="plate_measurements.csv")
    ap.add_argument("--pairs", required=True, type=Path, help="pairs_processed.csv")
    ap.add_argument("--out", type=Path, default=Path("config/serving_reference.csv"))
    ap.add_argument("--min-n", type=int, default=10, help="warn when a class has fewer plates than this")
    args = ap.parse_args()

    with open(args.measurements, newline="") as f:
        measure_rows = list(csv.DictReader(f))
    with open(args.pairs, newline="") as f:
        pair_rows = list(csv.DictReader(f))
    rows, warnings = build_reference(measure_rows, pair_rows, args.min_n)
    if not rows:
        sys.exit("no usable before areas found")
    for w in warnings:
        print("WARNING", w)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REF_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['cls']:<12}{r['scale_ref']:<7}{r['normal_area']:>10}  n={r['n_plates']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
