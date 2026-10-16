"""Run the whole thing on generated plate data. All outputs are SYNTHETIC.

A: the 14 real register meals (12-16 Oct) with generated plates.
B: 8 generated weeks of register + plates, to test trends and suggestions.

    python demo.py
"""
import json
from pathlib import Path

import numpy as np

import evaluate
import loaders
import pipeline
from served import served_dishes
from synthetic import plate_waste_ranges, synthetic_plates, synthetic_register

ROOT = Path(__file__).resolve().parent


def write_inputs(folder, register, pairs, plates, truth):
    folder.mkdir(parents=True, exist_ok=True)
    register.to_csv(folder / "register.csv", index=False)
    pairs.to_csv(folder / "pairs_processed.csv", index=False)
    plates.to_csv(folder / "plate_measurements.csv", index=False)
    truth.to_csv(folder / "TRUTH_true_kg_per_class.csv", index=False)


def scenario(name, register, cfg, lookup, aliases, rng, planted):
    served = served_dishes(register, lookup, aliases, cfg)
    pairs, plates, truth = synthetic_plates(register, served, cfg, rng)
    inputs = ROOT / "data" / "synthetic" / name
    write_inputs(inputs, register, pairs, plates, truth)
    # read back through the normal loaders, same as real files
    reg = loaders.load_register(inputs / "register.csv")
    prs = loaders.load_pairs(inputs / "pairs_processed.csv")
    pls = loaders.load_plates(inputs / "plate_measurements.csv", cfg["emitted_classes"])
    out = ROOT / "outputs" / name
    res = pipeline.run(reg, prs, pls, cfg, out, title=name.replace("_", " "))
    err, rows = evaluate.split_error(res["dish_waste"], truth)
    det, false_pos = evaluate.detection(res["flags"], planted)
    rows.to_csv(out / "SYNTHETIC_split_vs_truth.csv", index=False)
    det.to_csv(out / "SYNTHETIC_planted_detection.csv", index=False)
    return res, err, det, false_pos


def main():
    cfg = loaders.load_config()
    rng = np.random.default_rng(cfg["synthetic"]["seed"])
    lookup, aliases, _ = pipeline.load_reference(cfg)
    real = loaders.load_register(ROOT / "data" / "real" / "register.csv")
    planted = cfg["synthetic"]["planted_dishes"]

    a = scenario("A_real_register_SYNTHETIC_plates", real, cfg, lookup, aliases, rng, planted)
    reg_b = synthetic_register(lookup, plate_waste_ranges(real), cfg, rng)
    b = scenario("B_SYNTHETIC_8_weeks", reg_b, cfg, lookup, aliases, rng, planted)

    summary = {"A_real_register_SYNTHETIC_plates": a[1], "B_SYNTHETIC_8_weeks": b[1]}
    (ROOT / "outputs" / "SYNTHETIC_metrics.json").write_text(json.dumps(summary, indent=2))
    for name, (res, err, det, fp) in [("A", a), ("B", b)]:
        print(f"\n=== Scenario {name} (SYNTHETIC) ===")
        print(res["meals"]["status"].value_counts().to_string())
        print("split error:", json.dumps(err))
        print("trend labels:", res["flags"]["trend"].value_counts().to_dict())
        print(det.to_string(index=False))
        print("persistent but not planted:", list(fp["dish"]))


if __name__ == "__main__":
    main()
