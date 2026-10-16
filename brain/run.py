"""Run the brain on a register and the vision output files.

    python run.py --register data/real/register.csv \
                  --pairs path/to/pairs_processed.csv \
                  --plates path/to/plate_measurements.csv \
                  --out outputs/my_run
"""
import argparse

import loaders
import pipeline


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", required=True)
    ap.add_argument("--pairs", required=True, help="pairs_processed.csv from vision")
    ap.add_argument("--plates", required=True, help="plate_measurements.csv from vision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = loaders.load_config(a.config)
    res = pipeline.run(loaders.load_register(a.register), loaders.load_pairs(a.pairs),
                       loaders.load_plates(a.plates, cfg["emitted_classes"]), cfg, a.out)
    print(f"Wrote {a.out}: {len(res['dish_waste'])} dish rows, {len(res['flags'])} flag rows.")


if __name__ == "__main__":
    main()
