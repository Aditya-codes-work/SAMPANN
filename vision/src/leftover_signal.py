"""After-photo leftover signal, for live use (no before photo needed).

For every after photo, writes one row per food class found to plate_signal.csv:
    date, meal, photo_id, cls, area_frac, leftover_level, leftover_share, conf, model_version

area_frac       class area / thali area (or / whole photo if no thali was found)
leftover_level  0 none, 1 little, 2 half, 3 most: area_frac compared with that class's
                normal serving area from the reference table (blank if the table has
                no value yet for that class)
leftover_share  class area / all leftover food area in the photo (sums to 1 per photo)
conf            mean confidence of that class's masks

photo_status.csv has one row per photo (ok / empty / failed, and scale_ref thali or
image). Empty plates have no rows in plate_signal.csv, so count plates from here.
scale_ref = image means no thali was found and area_frac depends on framing.

Overlapping masks: the pixel goes to the more confident mask, as in measure_pairs.

    python src/leftover_signal.py --weights weights/sampann_seg_v1.pt --photos data/after --out outputs/signal

With no --weights (or a .pt that isn't there) it falls back to the colour heuristic in
heuristic_segmenter.py, so the path to plate_signal.csv runs with no trained model. Rows from
the fallback have model_version heuristic_colour_v0: they show the pipeline, not a measurement.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from common import list_images, load_classes, parse_photo_name
from measure_pairs import ImageMeasure, measure_image

SIGNAL_COLUMNS = ["date", "meal", "photo_id", "cls", "area_frac", "leftover_level",
                  "leftover_share", "conf", "model_version"]
STATUS_COLUMNS = ["date", "meal", "photo_id", "status", "scale_ref", "n_classes", "model_version"]
DEFAULT_CUTS = (0.10, 0.35, 0.65)
DEFAULT_REFERENCE = Path(__file__).resolve().parent.parent / "config" / "serving_reference.csv"


def load_reference(path: Path) -> dict[tuple[str, str], float]:
    """(cls, scale_ref) -> normal serving area. Rows with a blank normal_area are skipped."""
    ref = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            v = row.get("normal_area", "").strip()
            if v:
                ref[(row["cls"], row["scale_ref"])] = float(v)
    return ref


def level_for(area_frac: float, normal: float | None, cuts=DEFAULT_CUTS) -> int | str:
    if not normal:
        return ""
    ratio = area_frac / normal
    if ratio < cuts[0]:
        return 0
    if ratio < cuts[1]:
        return 1
    if ratio < cuts[2]:
        return 2
    return 3


def photo_rows(info: dict, photo_id: str, m: ImageMeasure | None, ref: dict, model_version: str,
               cuts=DEFAULT_CUTS) -> tuple[dict, list[dict]]:
    base = {"date": info["date"], "meal": info["meal"], "photo_id": photo_id}
    if m is None:
        return {**base, "status": "failed", "scale_ref": "", "n_classes": 0, "model_version": model_version}, []
    scale_ref = "thali" if m.thali_px > 0 else "image"
    denom = m.thali_px if scale_ref == "thali" else m.total_px
    total_food = sum(m.food_px.values())
    status = {**base, "status": "ok" if total_food else "empty", "scale_ref": scale_ref,
              "n_classes": len(m.food_px), "model_version": model_version}
    rows = []
    for c in sorted(m.food_px):
        area = m.food_px[c] / denom
        rows.append({
            **base,
            "cls": c,
            "area_frac": round(area, 6),
            "leftover_level": level_for(area, ref.get((c, scale_ref)), cuts),
            "leftover_share": round(m.food_px[c] / total_food, 6),
            "conf": round(float(np.mean(m.confs[c])), 4),
            "model_version": model_version,
        })
    return status, rows


def read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["photo_id"] for r in csv.DictReader(f)}


def write_csv(path: Path, cols: list[str], rows: list[dict], append: bool) -> None:
    new = not (append and path.exists())
    with open(path, "w" if new else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(rows)


def find_photos(folder: Path, date: str | None = None, meal: str | None = None) -> tuple[list, list[str]]:
    photos, warnings = [], []
    for p in list_images(folder):
        info = parse_photo_name(p.stem)
        if info is None and date and meal:
            info = {"date": date, "meal": meal, "plate": p.stem, "side": None}
        if info is None:
            warnings.append(f"skipped {p.name}: name is not YYYY-MM-DD_meal_ID[_after] (or pass --date and --meal)")
            continue
        if info["side"] == "before":
            warnings.append(f"skipped {p.name}: before photo")
            continue
        photos.append((p, info))
    return photos, warnings


def run(photos: list, segmenter, food: set[str], scale: str | None, ref: dict, model_version: str,
        cuts=DEFAULT_CUTS, overlay_dir: Path | None = None, skip_ids: set[str] = frozenset()):
    status_rows, signal_rows = [], []
    for p, info in photos:
        if p.stem in skip_ids:
            continue
        try:
            dets, shape = segmenter(str(p), overlay_dir)
            m = measure_image(dets, food, scale, shape)
        except Exception as e:
            print(f"WARNING could not process {p.name}: {e}", file=sys.stderr)
            m = None
        s, rows = photo_rows(info, p.stem, m, ref, model_version, cuts)
        status_rows.append(s)
        signal_rows.extend(rows)
    return status_rows, signal_rows


def make_segmenter(weights: Path | None, **yolo_kwargs):
    """(segmenter, model_version). YOLO when the .pt exists and ultralytics imports, else the heuristic."""
    if weights is not None and Path(weights).exists():
        try:
            from measure_pairs import YoloSegmenter
            return YoloSegmenter(Path(weights), **yolo_kwargs), Path(weights).name
        except ImportError as e:
            print(f"WARNING could not load ultralytics ({e}); using the colour heuristic", file=sys.stderr)
    elif weights is not None:
        print(f"WARNING {weights} not found; using the colour heuristic", file=sys.stderr)
    else:
        print("WARNING no --weights given; using the colour heuristic (not a trained model)", file=sys.stderr)
    from heuristic_segmenter import MODEL_VERSION, HeuristicSegmenter
    return HeuristicSegmenter(), MODEL_VERSION


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=None,
                    help="trained .pt; if missing, the colour heuristic fallback is used")
    ap.add_argument("--photos", required=True, type=Path, help="folder of after photos")
    ap.add_argument("--out", type=Path, default=Path("outputs/signal"))
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="normal serving areas per class")
    ap.add_argument("--cuts", type=float, nargs=3, default=DEFAULT_CUTS, metavar=("LITTLE", "HALF", "MOST"),
                    help="area / normal area where each level starts (default 0.10 0.35 0.65)")
    ap.add_argument("--classes", type=Path, default=None, help="default: ../classes.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--date", default=None, help="date for photos whose names can't be read")
    ap.add_argument("--meal", default=None, help="meal for photos whose names can't be read")
    ap.add_argument("--append", action="store_true", help="add to existing csvs, skipping photos already done")
    ap.add_argument("--overlays", type=Path, default=None)
    args = ap.parse_args()

    photos, warnings = find_photos(args.photos, args.date, args.meal)
    for w in warnings:
        print("WARNING", w, file=sys.stderr)
    if not photos:
        sys.exit("no after photos found")

    ref = load_reference(args.reference) if args.reference.exists() else {}
    if not ref:
        print("WARNING reference table is empty, leftover_level will be blank. Run make_reference.py first.",
              file=sys.stderr)

    cfg = load_classes(args.classes)
    seg, model_version = make_segmenter(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device)
    names = set(seg.names.values())
    food = names & set(cfg["emitted_classes"])
    scale = cfg.get("scale_reference_class")
    scale = scale if scale in names else None
    if not food:
        sys.exit("model has none of the classes in classes.yaml")
    if scale is None:
        print("WARNING model has no thali class: every photo uses image area (scale_ref = image)", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    skip = read_ids(args.out / "photo_status.csv") if args.append else set()
    status_rows, signal_rows = run(photos, seg, food, scale, ref, model_version, tuple(args.cuts),
                                   args.overlays, skip)
    write_csv(args.out / "plate_signal.csv", SIGNAL_COLUMNS, signal_rows, args.append)
    write_csv(args.out / "photo_status.csv", STATUS_COLUMNS, status_rows, args.append)
    n_image = sum(r["scale_ref"] == "image" for r in status_rows)
    print(f"{len(status_rows)} photos ({len(skip)} already done), {len(signal_rows)} class rows -> {args.out}/")
    if n_image:
        print(f"{n_image} photos had no thali, so their areas depend on framing (scale_ref = image)")


if __name__ == "__main__":
    main()
