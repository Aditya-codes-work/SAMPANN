"""Check a YOLO segmentation dataset before training.

Works on a CVAT export (images/train, labels/train) or on our split folders
(train/images, train/labels). Errors stop training; warnings are worth a look.

Errors: unknown class id, box-only line (no polygon), odd number of
coordinates, polygon with under 3 points, coordinates outside 0-1, zero-area
polygon, image with no label file, class names in data.yaml not in classes.yaml.
Warnings: empty label file (counted as background), label file with no image,
data.yaml class order different from classes.yaml.

    python src/check_labels.py --data data/mess_export
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from common import find_image_label_dirs, list_images, load_classes, read_data_yaml, training_classes


def polygon_area(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(s) / 2


def check_line(line: str, nc: int, min_area: float = 1e-6) -> str | None:
    """Returns a problem description, or None if the line is fine."""
    parts = line.split()
    try:
        cid = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return "not numbers"
    if cid < 0 or cid >= nc:
        return f"unknown class id {cid}"
    if len(coords) == 4:
        return "box only, no polygon"
    if len(coords) % 2:
        return "odd number of coordinates"
    if len(coords) < 6:
        return "polygon has fewer than 3 points"
    if any(v < -0.001 or v > 1.001 for v in coords):
        return "coordinates outside 0-1 (not normalised?)"
    if polygon_area(coords[0::2], coords[1::2]) < min_area:
        return "zero-area polygon"
    return None


def check_dataset(root: Path, cfg: dict) -> dict:
    names = read_data_yaml(root)
    wanted = training_classes(cfg)
    errors, warnings = [], []
    unknown_names = [n for n in names if n not in wanted]
    if unknown_names:
        errors.append(f"data.yaml has class names not in classes.yaml: {unknown_names} "
                      f"(CVAT labels must be spelled exactly like {wanted})")
    elif names != wanted[:len(names)]:
        warnings.append(f"data.yaml class order {names} differs from classes.yaml {wanted}; "
                        "split_by_day.py fixes this by name")

    per_class, images_per_class = Counter(), Counter()
    n_images = n_empty = 0
    folders = find_image_label_dirs(root)
    if not folders:
        errors.append(f"no image folders found under {root}")
    for img_dir, lbl_dir in folders:
        images = list_images(img_dir)
        stems = {p.stem for p in images}
        for img in images:
            n_images += 1
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                errors.append(f"{img.name}: no label file")
                continue
            lines = [l for l in lbl.read_text().splitlines() if l.strip()]
            if not lines:
                n_empty += 1
                continue
            seen = set()
            for k, line in enumerate(lines, 1):
                problem = check_line(line, len(names))
                if problem:
                    errors.append(f"{lbl.name} line {k}: {problem}")
                    continue
                cls = names[int(float(line.split()[0]))]
                per_class[cls] += 1
                seen.add(cls)
            images_per_class.update(seen)
        if lbl_dir.exists():
            for lbl in lbl_dir.glob("*.txt"):
                if lbl.stem not in stems:
                    warnings.append(f"{lbl.name}: label file with no image")
    if n_empty:
        warnings.append(f"{n_empty} images have an empty label file (trained as background)")

    return {
        "images": n_images,
        "empty_label_files": n_empty,
        "instances_per_class": {n: per_class.get(n, 0) for n in names},
        "images_per_class": {n: images_per_class.get(n, 0) for n in names},
        "errors": errors,
        "warnings": warnings,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="dataset folder with data.yaml")
    ap.add_argument("--classes", type=Path, default=None, help="default: ../classes.yaml")
    ap.add_argument("--report", type=Path, default=None, help="optional json report")
    ap.add_argument("--max-print", type=int, default=30, help="how many errors to print")
    args = ap.parse_args()

    rep = check_dataset(args.data, load_classes(args.classes))
    print(f"{rep['images']} images, {rep['empty_label_files']} empty label files")
    print(f"{'class':<12}{'instances':>10}{'images':>8}")
    for n, c in rep["instances_per_class"].items():
        print(f"{n:<12}{c:>10}{rep['images_per_class'][n]:>8}")
    for w in rep["warnings"]:
        print("WARNING", w)
    for e in rep["errors"][:args.max_print]:
        print("ERROR", e)
    if len(rep["errors"]) > args.max_print:
        print(f"... and {len(rep['errors']) - args.max_print} more errors")
    if args.report:
        args.report.write_text(json.dumps(rep, indent=2))
    if rep["errors"]:
        sys.exit(f"{len(rep['errors'])} errors, fix them before training")
    print("OK")


if __name__ == "__main__":
    main()
