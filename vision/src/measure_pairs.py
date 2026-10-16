"""Measure leftover area per food class for before/after plate photos.

Input is either a CSV (--pairs, columns pair_id, date, meal, before_img,
after_img, is_synthetic) or a folder of photos named
YYYY-MM-DD_meal_PAIRID_before.jpg / _after.jpg (--photos-dir).

Writes pairs_processed.csv (one row per pair) and plate_measurements.csv
(one row per pair and class seen in either photo).

    python src/measure_pairs.py --weights weights/best.pt --photos-dir data/pairs --out outputs/
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common import IMAGE_EXTS, load_classes

PAIRS_COLUMNS = ["pair_id", "date", "meal", "status", "scale_ref", "model_version", "is_synthetic"]
MEASURE_COLUMNS = [
    "pair_id", "date", "meal", "visual_class", "area_before", "area_after",
    "leftover_fraction", "confidence", "qc_flag", "is_synthetic",
]
MEALS = {"breakfast", "lunch", "dinner"}
_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_([a-z]+)_([A-Za-z0-9-]+)_(before|after)$")


@dataclass
class Pair:
    pair_id: str
    date: str
    meal: str
    before_img: str
    after_img: str
    is_synthetic: bool = False


@dataclass
class Detection:
    cls: str
    conf: float
    mask: np.ndarray  # bool, HxW


@dataclass
class ImageMeasure:
    """Pixel areas for one photo. Overlapping masks of the same class count once."""
    food_px: dict[str, int] = field(default_factory=dict)
    confs: dict[str, list[float]] = field(default_factory=dict)
    thali_px: int = 0
    total_px: int = 0


def _to_bool(v) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def read_manifest(path: Path) -> list[Pair]:
    pairs = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            missing = {"pair_id", "date", "meal", "before_img", "after_img"} - set(row)
            if missing:
                raise ValueError(f"{path} is missing columns {sorted(missing)}")
            base = path.parent
            pairs.append(Pair(
                row["pair_id"], row["date"], row["meal"].strip().lower(),
                str((base / row["before_img"]).resolve()) if not Path(row["before_img"]).is_absolute() else row["before_img"],
                str((base / row["after_img"]).resolve()) if not Path(row["after_img"]).is_absolute() else row["after_img"],
                _to_bool(row.get("is_synthetic", "false")),
            ))
    return pairs


def pairs_from_folder(folder: Path) -> tuple[list[Pair], list[str]]:
    found: dict[tuple, dict[str, Path]] = {}
    warnings = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        m = _NAME.match(p.stem)
        if not m or m.group(2) not in MEALS:
            warnings.append(f"skipped {p.name}: name is not YYYY-MM-DD_meal_PAIRID_before|after")
            continue
        date, meal, pid, side = m.groups()
        found.setdefault((date, meal, pid), {})[side] = p
    pairs = []
    for (date, meal, pid), sides in sorted(found.items()):
        if set(sides) != {"before", "after"}:
            warnings.append(f"skipped pair {date}_{meal}_{pid}: missing {({'before', 'after'} - set(sides)).pop()} photo")
            continue
        pairs.append(Pair(f"{date}_{meal}_{pid}", date, meal, str(sides["before"]), str(sides["after"])))
    return pairs, warnings


def measure_image(dets: list[Detection], food_classes: set[str], scale_class: str | None,
                  shape: tuple[int, int]) -> ImageMeasure:
    m = ImageMeasure(total_px=int(shape[0] * shape[1]))
    thali = None

    # if two food masks overlap, the pixel goes to the more confident one,
    # so the same gravy can't be counted as both sabzi and dal
    best_conf = np.zeros(shape[:2], dtype=float)
    owner = np.full(shape[:2], -1, dtype=int)
    food_dets = []
    for d in dets:
        if scale_class and d.cls == scale_class:
            thali = d.mask if thali is None else (thali | d.mask)
        elif d.cls in food_classes:
            take = d.mask & (d.conf > best_conf)
            best_conf[take] = d.conf
            owner[take] = len(food_dets)
            food_dets.append(d)
            m.confs.setdefault(d.cls, []).append(float(d.conf))

    for i, d in enumerate(food_dets):
        px = int((owner == i).sum())
        if px > 0:
            m.food_px[d.cls] = m.food_px.get(d.cls, 0) + px
    m.thali_px = int(thali.sum()) if thali is not None else 0
    return m


def rows_for_pair(pair: Pair, before: ImageMeasure | None, after: ImageMeasure | None,
                  model_version: str, low_conf: float = 0.5) -> tuple[dict, list[dict]]:
    # before/after is None when the photo couldn't be read
    base = {"pair_id": pair.pair_id, "date": pair.date, "meal": pair.meal,
            "is_synthetic": str(pair.is_synthetic).lower()}
    scale_ref = "thali" if (before and after and before.thali_px > 0 and after.thali_px > 0) else "image"
    status_row = {**base, "status": "ok", "scale_ref": scale_ref, "model_version": model_version}
    if before is None or after is None or sum(before.food_px.values()) == 0:
        status_row["status"] = "failed"
        return status_row, []

    def denom(m: ImageMeasure) -> int:
        return m.thali_px if scale_ref == "thali" else m.total_px

    rows = []
    classes = sorted(set(before.food_px) | set(after.food_px))
    for c in classes:
        a_b = before.food_px.get(c, 0) / denom(before)
        a_a = after.food_px.get(c, 0) / denom(after)
        confs = before.confs.get(c, []) + after.confs.get(c, [])
        rows.append(build_row(base, c, a_b, a_a, float(np.mean(confs)) if confs else 0.0, low_conf))
    return status_row, rows


def build_row(base: dict, visual_class: str, area_before: float, area_after: float,
              confidence: float, low_conf: float = 0.5) -> dict:
    lf = (area_after / area_before) if area_before > 0 else None  # not clipped to 1
    if confidence < low_conf:
        qc = "low_conf"
    elif lf is not None and lf > 1.0:
        qc = "after_gt_before"
    else:
        qc = "ok"
    return {
        **{k: base[k] for k in ("pair_id", "date", "meal")},
        "visual_class": visual_class,
        "area_before": round(area_before, 6),
        "area_after": round(area_after, 6),
        "leftover_fraction": "" if lf is None else round(lf, 6),
        "confidence": round(confidence, 4),
        "qc_flag": qc,
        "is_synthetic": base["is_synthetic"],
    }


def write_outputs(out_dir: Path, status_rows: list[dict], measure_rows: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, cols, rows in (("pairs_processed.csv", PAIRS_COLUMNS, status_rows),
                             ("plate_measurements.csv", MEASURE_COLUMNS, measure_rows)):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


class YoloSegmenter:

    def __init__(self, weights: Path, conf: float = 0.25, imgsz: int = 640, device: str = "cpu"):
        from ultralytics import YOLO  # lazy import so tests don't need torch

        self.model = YOLO(str(weights))
        self.names = self.model.names
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, image: str, overlay_dir: Path | None = None) -> tuple[list[Detection], tuple[int, int]]:
        r = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               retina_masks=True, verbose=False)[0]
        shape = r.orig_shape
        dets = []
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            for k in range(len(r.boxes)):
                dets.append(Detection(self.names[int(r.boxes.cls[k])], float(r.boxes.conf[k]), masks[k]))
        if overlay_dir is not None:
            import cv2

            overlay_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay_dir / Path(image).name), r.plot())
        return dets, shape


def run(pairs: list[Pair], segmenter, food_classes: set[str], scale_class: str | None,
        model_version: str, low_conf: float, overlay_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    status_rows, measure_rows = [], []
    for pair in pairs:
        measures = []
        for img in (pair.before_img, pair.after_img):
            try:
                dets, shape = segmenter(img, overlay_dir)
                measures.append(measure_image(dets, food_classes, scale_class, shape))
            except Exception as e:  # bad or missing photo: mark the pair failed and continue
                print(f"WARNING {pair.pair_id}: could not process {img}: {e}", file=sys.stderr)
                measures.append(None)
        s, rows = rows_for_pair(pair, measures[0], measures[1], model_version, low_conf)
        status_rows.append(s)
        measure_rows.extend(rows)
    return status_rows, measure_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pairs", type=Path, help="plate_pairs.csv manifest")
    src.add_argument("--photos-dir", type=Path, help="folder of YYYY-MM-DD_meal_ID_before|after images")
    ap.add_argument("--weights", required=True, type=Path, help="trained YOLOv8-seg weights (best.pt)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--classes", type=Path, default=None, help="default: ../classes.yaml")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence kept")
    ap.add_argument("--low-conf", type=float, default=0.5, help="flag rows with mean confidence below this")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu", help="cpu (default), 0 for an NVIDIA GPU, mps for Apple silicon")
    ap.add_argument("--overlays", type=Path, default=None, help="optional folder for annotated images")
    ap.add_argument("--synthetic", action="store_true", help="mark every row is_synthetic=true (folder mode)")
    args = ap.parse_args()

    cfg = load_classes(args.classes)
    if args.pairs:
        pairs = read_manifest(args.pairs)
    else:
        pairs, warnings = pairs_from_folder(args.photos_dir)
        for w in warnings:
            print("WARNING", w, file=sys.stderr)
        for p in pairs:
            p.is_synthetic = args.synthetic
    if not pairs:
        sys.exit("no photo pairs found")

    seg = YoloSegmenter(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device)
    model_names = set(seg.names.values())
    food = model_names & set(cfg["emitted_classes"])
    scale = cfg.get("scale_reference_class")
    unknown = model_names - food - {scale}
    if unknown:
        print(f"WARNING: ignoring model classes not in classes.yaml: {sorted(unknown)}", file=sys.stderr)
    if not food:
        sys.exit("model has none of the emitted classes; is this the SAMPANN seg model?")

    status_rows, measure_rows = run(pairs, seg, food, scale if scale in model_names else None,
                                    args.weights.name, args.low_conf, args.overlays)
    write_outputs(args.out, status_rows, measure_rows)
    n_ok = sum(r["status"] == "ok" for r in status_rows)
    print(f"{len(status_rows)} pairs ({n_ok} ok), {len(measure_rows)} class rows -> {args.out}/")


if __name__ == "__main__":
    main()
