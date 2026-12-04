"""Pick the photos the model is least sure about, to label next in CVAT.

uncertainty = 1 - mean mask confidence in the photo. mixed_overlap is the share
of food pixels claimed by masks of two different classes (often sabzi vs dal).
Photos with nothing detected are usually clean plates, so they go last unless
--include-empty is given.

Held-out test days must never be picked (--exclude-days), and photos already
labelled can be skipped with --exclude-list (a split_manifest.csv or a txt of names).

    python src/select_for_labelling.py --weights weights/sampann_seg_v1.pt --photos data/unlabelled \
        --n 100 --exclude-days 2026-10-17 --copy-to data/round2
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from common import list_images, parse_photo_name

SELECT_COLUMNS = ["photo", "date", "meal", "uncertainty", "n_masks", "mixed_overlap"]


def score_photo(dets) -> dict:
    if not dets:
        return {"uncertainty": 1.0, "n_masks": 0, "mixed_overlap": 0.0}
    confs = [d.conf for d in dets]
    shape = dets[0].mask.shape
    classes = sorted({d.cls for d in dets})
    count = np.zeros(shape, dtype=int)
    for c in classes:
        union = np.zeros(shape, dtype=bool)
        for d in dets:
            if d.cls == c:
                union |= d.mask
        count += union
    food = (count > 0).sum()
    mixed = float((count > 1).sum() / food) if food else 0.0
    return {"uncertainty": round(1 - float(np.mean(confs)), 4), "n_masks": len(dets),
            "mixed_overlap": round(mixed, 4)}


def read_exclude_list(path: Path) -> set[str]:
    text = path.read_text().splitlines()
    if text and text[0].startswith("file,"):
        names = [r["file"] for r in csv.DictReader(text)]
    else:
        names = [t.strip() for t in text if t.strip()]
    # split_by_day adds a mess__ prefix
    return {Path(n).stem.split("__", 1)[-1] for n in names}


def pick(rows: list[dict], n: int, max_per_meal: int | None = None, include_empty: bool = False) -> list[dict]:
    def key(r):
        empty = r["n_masks"] == 0 and not include_empty
        return (empty, -r["uncertainty"], -r["mixed_overlap"], r["photo"])

    chosen, per_meal = [], Counter()
    for r in sorted(rows, key=key):
        if len(chosen) >= n:
            break
        m = (r["date"], r["meal"])
        if max_per_meal and per_meal[m] >= max_per_meal:
            continue
        chosen.append(r)
        per_meal[m] += 1
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--photos", required=True, type=Path, help="folder of photos not labelled yet")
    ap.add_argument("--n", type=int, default=100, help="how many photos to pick")
    ap.add_argument("--exclude-days", nargs="*", default=[], help="held-out test (and valid) days")
    ap.add_argument("--exclude-list", type=Path, default=None, help="split_manifest.csv or txt of labelled photos")
    ap.add_argument("--max-per-meal", type=int, default=None, help="spread the picks over meals")
    ap.add_argument("--include-empty", action="store_true", help="treat photos with no masks like the rest")
    ap.add_argument("--out", type=Path, default=Path("selection.csv"))
    ap.add_argument("--copy-to", type=Path, default=None, help="copy picked photos here, ready for prelabel.py")
    ap.add_argument("--conf", type=float, default=0.10, help="low on purpose, so unsure masks count")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    skip = read_exclude_list(args.exclude_list) if args.exclude_list else set()
    photos = []
    for p in list_images(args.photos):
        info = parse_photo_name(p.stem) or {"date": "", "meal": ""}
        if info["date"] in args.exclude_days or p.stem in skip:
            continue
        photos.append((p, info))
    if not photos:
        sys.exit("no photos left to choose from")

    from measure_pairs import YoloSegmenter

    seg = YoloSegmenter(args.weights, conf=args.conf, device=args.device)
    rows = []
    for p, info in photos:
        try:
            dets, _ = seg(str(p))
        except Exception as e:
            print(f"WARNING could not process {p.name}: {e}", file=sys.stderr)
            continue
        rows.append({"photo": p.name, "date": info["date"], "meal": info["meal"], **score_photo(dets)})

    chosen = pick(rows, args.n, args.max_per_meal, args.include_empty)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SELECT_COLUMNS)
        w.writeheader()
        w.writerows(chosen)
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for r in chosen:
            shutil.copy2(args.photos / r["photo"], args.copy_to / r["photo"])
    print(f"picked {len(chosen)} of {len(rows)} photos -> {args.out}")


if __name__ == "__main__":
    main()
