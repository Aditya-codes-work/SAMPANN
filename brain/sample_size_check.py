"""SYNTHETIC check: split error vs number of plates photographed per meal.

Runs on the 14 real register meals with generated plates, with density 1.0 and with the
generator's true densities, and compares against an equal split.
Writes outputs/SYNTHETIC_sample_size.csv.

    python sample_size_check.py
"""
import copy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
import loaders
import pipeline
from served import served_dishes
from synthetic import synthetic_plates

ROOT = Path(__file__).resolve().parent


def main(plate_counts=(5, 10, 25, 50, 100), repeats=10):
    base = loaders.load_config()
    lookup, aliases, _ = pipeline.load_reference(base)
    real = loaders.load_register(ROOT / "data" / "real" / "register.csv")
    rows = []
    for n in plate_counts:
        for density in ["1.0 (base model)", "true (generator)"]:
            cfg = copy.deepcopy(base)
            cfg["synthetic"]["plates_sampled"] = [n, n]
            if density.startswith("true"):
                cfg["density"] = dict(cfg["synthetic"]["true_density"])
            rng = np.random.default_rng(base["synthetic"]["seed"])
            served = served_dishes(real, lookup, aliases, cfg)
            area, naive = [], []
            for _ in range(repeats):
                pairs, plates, truth = synthetic_plates(real, served, cfg, rng)
                with tempfile.TemporaryDirectory() as d:
                    res = pipeline.run(real, pairs, plates, cfg, d)
                err, _ = evaluate.split_error(res["dish_waste"], truth)
                area.append(err["area_share"]["wape"])
                naive.append(err["naive_equal_split"]["wape"])
            rows.append({"plates_per_meal": n, "density_used": density,
                         "area_share_wape": round(float(np.mean(area)), 3),
                         "naive_equal_split_wape": round(float(np.mean(naive)), 3),
                         "repeats": repeats, "is_synthetic": True})
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "SYNTHETIC_sample_size.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
