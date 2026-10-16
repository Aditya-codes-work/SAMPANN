"""Generate SYNTHETIC versions of the two output CSVs, for testing brain/ before
we have real photos.

All rows have is_synthetic=true and model_version=SYNTHETIC. The leftover
fractions used are saved to synthetic_truth.csv.

    python src/make_synthetic.py --out outputs/synthetic
    python src/make_synthetic.py --out outputs/synthetic --meals meals.csv   # needs date, meal columns
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

from measure_pairs import build_row, write_outputs

# Classes that usually appear on the plate for each meal (from the menu).
CLASSES_BY_MEAL = {
    "breakfast": ["flatbread", "curd", "other"],
    "lunch": ["rice", "flatbread", "dal_legume", "sabzi", "curd"],
    "dinner": ["rice", "flatbread", "dal_legume", "sabzi", "other"],
}
# Made-up mean leftover fraction per class.
TRUE_LEFTOVER = {"rice": 0.25, "flatbread": 0.15, "dal_legume": 0.10, "sabzi": 0.30, "curd": 0.05, "other": 0.20}


def default_meals(start: date, days: int) -> list[tuple[str, str]]:
    return [((start + timedelta(d)).isoformat(), m) for d in range(days) for m in ("breakfast", "lunch", "dinner")]


def generate(meals: list[tuple[str, str]], plates_per_meal=(5, 12), seed: int = 7, fail_rate: float = 0.05):
    rng = random.Random(seed)
    status_rows, measure_rows, truth = [], [], []
    for d, meal in meals:
        classes = CLASSES_BY_MEAL.get(meal, CLASSES_BY_MEAL["lunch"])
        for k in range(rng.randint(*plates_per_meal)):
            pid = f"{d}_{meal}_S{k + 1:03d}"
            base = {"pair_id": pid, "date": d, "meal": meal, "is_synthetic": "true"}
            failed = rng.random() < fail_rate
            status_rows.append({**base, "status": "failed" if failed else "ok", "scale_ref": "thali",
                                "model_version": "SYNTHETIC"})
            if failed:
                continue
            for c in classes:
                if rng.random() < 0.15:  # student skipped this item
                    continue
                before = rng.uniform(0.04, 0.22)
                p_eaten_all = 0.35 if c != "sabzi" else 0.2
                true_lf = 0.0 if rng.random() < p_eaten_all else min(1.0, 2 * TRUE_LEFTOVER[c] * rng.betavariate(2, 2))
                after = max(0.0, before * true_lf * rng.uniform(0.85, 1.2))  # mask noise
                if rng.random() < 0.03:  # noisy mask, more area after than before
                    after = before * rng.uniform(1.02, 1.15)
                conf = rng.uniform(0.45, 0.95)
                measure_rows.append(build_row(base, c, before, after, conf))
                truth.append({"pair_id": pid, "visual_class": c, "true_leftover_fraction": round(true_lf, 6),
                              "is_synthetic": "true"})
            if rng.random() < 0.05:  # class detected only in the after photo
                measure_rows.append(build_row(base, "other", 0.0, rng.uniform(0.005, 0.02), rng.uniform(0.3, 0.6)))
    return status_rows, measure_rows, truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/synthetic"))
    ap.add_argument("--meals", type=Path, default=None, help="CSV with date, meal columns (e.g. the register meals)")
    ap.add_argument("--start", default="2026-10-12")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.meals:
        with open(args.meals, newline="") as f:
            meals = list(dict.fromkeys((r["date"], r["meal"].strip().lower()) for r in csv.DictReader(f)))
    else:
        meals = default_meals(date.fromisoformat(args.start), args.days)
    status_rows, measure_rows, truth = generate(meals, seed=args.seed)
    write_outputs(args.out, status_rows, measure_rows)
    with open(args.out / "synthetic_truth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "visual_class", "true_leftover_fraction", "is_synthetic"])
        w.writeheader()
        w.writerows(truth)
    print(f"SYNTHETIC: {len(status_rows)} pairs, {len(measure_rows)} class rows, {len(meals)} meals -> {args.out}/")


if __name__ == "__main__":
    main()
