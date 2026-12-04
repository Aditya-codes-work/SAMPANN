"""Split the labelled mess photos into train/valid/test by whole days, and add the
web photos to train only.

Mess photo names must look like 2026-10-17_lunch_A017_before.jpg. Every photo of
a held-out day (or meal / plate with --unit) goes to the same split, so a plate's
before and after photos can never end up on both sides.

Writes:
    out/train_web_mess/  mess train + all web photos
    out/train_web_only/  all web photos (for the ablation)
    out/valid/, out/test/   mess photos only
    out/data_web_mess.yaml, out/data_web_only.yaml   same valid/test, different train
    out/split_manifest.csv, out/split_report.json
Without --web only out/train_mess/ and out/data_mess_only.yaml are written.

Class ids are remapped by name to the classes.yaml order (food classes, then thali),
because CVAT can export labels in a different order.

    python src/split_by_day.py --mess data/mess_export --web data/clean --out data/final --test-days 2026-10-17
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from common import find_image_label_dirs, list_images, load_classes, parse_photo_name, read_data_yaml, training_classes


def remap_text(text: str, old_names: list[str], new_names: list[str]) -> str:
    out = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        name = old_names[int(float(parts[0]))]
        if name not in new_names:
            raise ValueError(f"class '{name}' is not in classes.yaml")
        out.append(" ".join([str(new_names.index(name))] + parts[1:]))
    return ("\n".join(out) + "\n") if out else ""


def collect(root: Path) -> list[tuple[Path, Path, list[str]]]:
    """(image, label file, data.yaml names) for every image under a dataset folder."""
    names = read_data_yaml(root)
    items = []
    for img_dir, lbl_dir in find_image_label_dirs(root):
        for img in list_images(img_dir):
            items.append((img, lbl_dir / (img.stem + ".txt"), names))
    return items


def unit_key(info: dict, unit: str) -> str:
    if unit == "day":
        return info["date"]
    if unit == "meal":
        return f"{info['date']}_{info['meal']}"
    return f"{info['date']}_{info['meal']}_{info['plate']}"


def choose_units(units: list[str], test_frac: float, val_frac: float, seed: int) -> tuple[set, set]:
    order = sorted(units)
    random.Random(seed).shuffle(order)
    n_test = max(1, round(len(order) * test_frac))
    n_val = max(1, round(len(order) * val_frac))
    if n_test + n_val >= len(order):
        raise ValueError(f"only {len(order)} groups; need at least {n_test + n_val + 1} for train, valid and test")
    return set(order[:n_test]), set(order[n_test:n_test + n_val])


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def split_dataset(mess_dirs: list[Path], web_dir: Path | None, out: Path, cfg: dict,
                  unit: str = "day", test_units: list[str] | None = None, val_units: list[str] | None = None,
                  test_frac: float = 0.2, val_frac: float = 0.15, seed: int = 42,
                  skip_bad_names: bool = False) -> dict:
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new folder")
    names = training_classes(cfg)

    mess, bad = [], []
    for d in mess_dirs:
        for img, lbl, old in collect(d):
            info = parse_photo_name(img.stem)
            if info is None:
                bad.append(img.name)
            else:
                mess.append((img, lbl, old, info))
    if bad and not skip_bad_names:
        raise ValueError(f"{len(bad)} mess photos have names we can't read, e.g. {bad[:5]}. "
                         "Rename them to YYYY-MM-DD_meal_PLATE_before|after.jpg or pass --skip-bad-names")
    if not mess:
        raise ValueError("no mess photos found")

    all_units = sorted({unit_key(x[3], unit) for x in mess})
    if test_units or val_units:
        test_set, val_set = set(test_units or []), set(val_units or [])
        missing = (test_set | val_set) - set(all_units)
        if missing:
            raise ValueError(f"held-out {unit}s not in the data: {sorted(missing)}. Have: {all_units}")
        if test_set & val_set:
            raise ValueError(f"{sorted(test_set & val_set)} is in both test and valid")
        if not test_set or not val_set:
            raise ValueError("give both --test-days and --val-days, or neither")
    else:
        test_set, val_set = choose_units(all_units, test_frac, val_frac, seed)

    web = collect(web_dir) if web_dir else []
    train_dirs = ["train_web_mess", "train_web_only"] if web_dir else ["train_mess"]

    # exact duplicate files: if a held-out photo is also in train, drop the train copy
    held_hashes = {md5(img) for img, _, _, info in mess if unit_key(info, unit) in test_set | val_set}
    leaks = []

    manifest = []
    counts = defaultdict(Counter)

    def place(img: Path, lbl: Path, old: list[str], split_dirs: list[str], prefix: str, row: dict):
        text = remap_text(lbl.read_text(), old, names) if lbl.exists() else ""
        new_name = f"{prefix}__{img.name}"
        for s in split_dirs:
            (out / s / "images").mkdir(parents=True, exist_ok=True)
            (out / s / "labels").mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, out / s / "images" / new_name)
            (out / s / "labels" / (Path(new_name).stem + ".txt")).write_text(text)
            counts[s]["images"] += 1
            for line in text.splitlines():
                counts[s][names[int(line.split()[0])]] += 1
        manifest.append({**row, "file": new_name, "split": "+".join(split_dirs)})

    for img, lbl, old, info in mess:
        k = unit_key(info, unit)
        if k in test_set:
            dirs = ["test"]
        elif k in val_set:
            dirs = ["valid"]
        else:
            if md5(img) in held_hashes:
                leaks.append(img.name)
                continue
            dirs = ["train_web_mess"] if web_dir else ["train_mess"]
        place(img, lbl, old, dirs, "mess", {"source": "mess", **info})

    for img, lbl, old in web:
        if md5(img) in held_hashes:
            leaks.append(img.name)
            continue
        place(img, lbl, old, ["train_web_mess", "train_web_only"], "web",
              {"source": "web", "date": "", "meal": "", "plate": "", "side": ""})

    for t in train_dirs:
        name = {"train_web_mess": "data_web_mess.yaml", "train_web_only": "data_web_only.yaml",
                "train_mess": "data_mess_only.yaml"}[t]
        data = {"path": str(out.resolve()), "train": f"{t}/images", "val": "valid/images",
                "test": "test/images", "nc": len(names), "names": names}
        (out / name).write_text(yaml.safe_dump(data, sort_keys=False))

    with open(out / "split_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "date", "meal", "plate", "side", "split"])
        w.writeheader()
        w.writerows(manifest)

    report = {
        "unit": unit,
        "test": sorted(test_set),
        "valid": sorted(val_set),
        "train": sorted(set(all_units) - test_set - val_set),
        "mess_photos": len(mess),
        "web_photos": len(web),
        "skipped_bad_names": bad,
        "dropped_from_train_as_exact_copies_of_held_out": leaks,
        "counts": {s: dict(c) for s, c in counts.items()},
        "settings": {"test_frac": test_frac, "val_frac": val_frac, "seed": seed},
    }
    (out / "split_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mess", required=True, type=Path, nargs="+", help="unzipped CVAT export folder(s)")
    ap.add_argument("--web", type=Path, default=None, help="cleaned web dataset (output of dedupe_split.py)")
    ap.add_argument("--out", required=True, type=Path, help="new folder to write (must not exist)")
    ap.add_argument("--classes", type=Path, default=None, help="default: ../classes.yaml")
    ap.add_argument("--unit", choices=["day", "meal", "plate"], default="day",
                    help="what is held out together (day is the strict one, use it for the paper)")
    ap.add_argument("--test-days", nargs="*", default=None, help="held-out test days (or meals/plates with --unit)")
    ap.add_argument("--val-days", nargs="*", default=None, help="validation days (or meals/plates with --unit)")
    ap.add_argument("--test-frac", type=float, default=0.2, help="used when no days are given")
    ap.add_argument("--val-frac", type=float, default=0.15, help="used when no days are given")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-bad-names", action="store_true", help="leave out photos with unreadable names")
    args = ap.parse_args()

    try:
        rep = split_dataset(args.mess, args.web, args.out, load_classes(args.classes), args.unit,
                            args.test_days, args.val_days, args.test_frac, args.val_frac, args.seed,
                            args.skip_bad_names)
    except (ValueError, FileExistsError) as e:
        sys.exit(f"ERROR {e}")
    print(json.dumps({k: rep[k] for k in ("unit", "test", "valid", "train", "counts")}, indent=2))
    if rep["dropped_from_train_as_exact_copies_of_held_out"]:
        print(f"dropped {len(rep['dropped_from_train_as_exact_copies_of_held_out'])} train photos "
              "that were exact copies of held-out photos")


if __name__ == "__main__":
    main()
