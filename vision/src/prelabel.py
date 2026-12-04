"""Run the trained model on a folder of photos and write draft labels that CVAT
can import (Ultralytics YOLO Segmentation format).

Writes into the --out folder:
    images_for_cvat/   the photos saved upright (phone EXIF rotation applied) and
                       shrunk to --max-side. Create the CVAT task from THESE, not
                       the originals, or the masks can land rotated on the photo.
    cvat_import.zip    data.yaml, train.txt, labels/train/*.txt (the drafts)

Class ids follow classes.yaml (food classes, then thali). Old model class names
like chapati or daal are mapped with legacy_mapping.

    python src/prelabel.py --weights weights/sampann_seg_v1.pt --photos data/new_photos --out data/drafts_round1
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

from common import list_images, load_classes, training_classes
from measure_pairs import Detection


def load_upright(path: Path, max_side: int = 1600) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def resolve_overlaps(dets: list[Detection]) -> list[Detection]:
    # same rule as measure_pairs: an overlapping pixel goes to the more confident mask
    if not dets:
        return []
    shape = dets[0].mask.shape
    best = np.zeros(shape, dtype=float)
    owner = np.full(shape, -1, dtype=int)
    for i, d in enumerate(dets):
        take = d.mask & (d.conf > best)
        best[take] = d.conf
        owner[take] = i
    out = []
    for i, d in enumerate(dets):
        m = owner == i
        if m.any():
            out.append(Detection(d.cls, d.conf, m))
    return out


def mask_to_polygons(mask: np.ndarray, min_area_px: int = 50, eps_frac: float = 0.002) -> list[list[float]]:
    """Outer contours of a bool mask as normalised [x1, y1, x2, y2, ...] lists."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area_px:
            continue
        eps = eps_frac * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) < 3:
            continue
        pts = []
        for x, y in c:
            pts += [min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)]
        polys.append(pts)
    return polys


def name_to_id(model_names: list[str], cfg: dict) -> tuple[dict[str, int], list[str]]:
    """Map model class names to ids in our class list. Returns (map, names we can't use)."""
    ours = training_classes(cfg)
    legacy = cfg.get("legacy_mapping", {})
    mapping, unused = {}, []
    for n in model_names:
        target = n if n in ours else legacy.get(n)
        if target in ours:
            mapping[n] = ours.index(target)
        else:
            unused.append(n)
    return mapping, unused


def label_lines(dets: list[Detection], ids: dict[str, int], min_area_px: int = 50) -> list[str]:
    lines = []
    for d in resolve_overlaps([d for d in dets if d.cls in ids]):
        for poly in mask_to_polygons(d.mask, min_area_px):
            lines.append(f"{ids[d.cls]} " + " ".join(f"{v:.5f}" for v in poly))
    return lines


def write_zip(out_zip: Path, items: list[tuple[str, Image.Image | None, list[str]]], names: list[str]) -> None:
    """items: (file name, upright image or None to leave images out, label lines)."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    data = {"path": ".", "train": "train.txt", "names": {i: n for i, n in enumerate(names)}}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", yaml.safe_dump(data, sort_keys=False))
        z.writestr("train.txt", "".join(f"images/train/{name}\n" for name, _, _ in items))
        for name, img, lines in items:
            stem = Path(name).stem
            z.writestr(f"labels/train/{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
            if img is not None:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=95)
                z.writestr(f"images/train/{name}", buf.getvalue())


def run(photos: list[Path], segmenter, ids: dict[str, int], max_side: int = 1600,
        min_area_px: int = 50) -> tuple[list, dict]:
    items, stats = [], {"photos": 0, "failed": 0, "no_detections": 0, "polygons": 0}
    for p in photos:
        try:
            img = load_upright(p, max_side)
            arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            dets, _ = segmenter(arr)
        except Exception as e:
            print(f"WARNING could not process {p.name}: {e}", file=sys.stderr)
            stats["failed"] += 1
            continue
        lines = label_lines(dets, ids, min_area_px)
        stats["photos"] += 1
        stats["polygons"] += len(lines)
        stats["no_detections"] += not lines
        items.append((p.stem + ".jpg", img, lines))
    return items, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--photos", required=True, type=Path, help="folder of photos")
    ap.add_argument("--out", type=Path, default=Path("drafts"), help="output folder (must not exist)")
    ap.add_argument("--classes", type=Path, default=None, help="default: ../classes.yaml")
    ap.add_argument("--conf", type=float, default=0.25, help="drop detections below this")
    ap.add_argument("--max-side", type=int, default=1600, help="resize longest side, 0 = keep size")
    ap.add_argument("--min-area", type=int, default=50, help="drop polygons smaller than this many pixels")
    ap.add_argument("--images-in-zip", action="store_true",
                    help="also put the images in cvat_import.zip (if your CVAT version wants them)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.out.exists():
        sys.exit(f"{args.out} already exists; choose a new folder")
    photos = list_images(args.photos)
    if not photos:
        sys.exit(f"no photos in {args.photos}")
    stems = [p.stem for p in photos]
    if len(set(stems)) != len(stems):
        sys.exit("two photos have the same name with different extensions; rename one")

    from measure_pairs import YoloSegmenter

    cfg = load_classes(args.classes)
    seg = YoloSegmenter(args.weights, conf=args.conf, device=args.device)
    ids, unused = name_to_id(list(seg.names.values()), cfg)
    if unused:
        print(f"WARNING model classes not in classes.yaml, ignored: {unused}", file=sys.stderr)
    if not ids:
        sys.exit("none of the model's classes are in classes.yaml")

    items, stats = run(photos, seg, ids, args.max_side, args.min_area)
    img_dir = args.out / "images_for_cvat"
    img_dir.mkdir(parents=True)
    for name, img, _ in items:
        img.save(img_dir / name, quality=95)
    zip_items = [(n, img if args.images_in_zip else None, lines) for n, img, lines in items]
    write_zip(args.out / "cvat_import.zip", zip_items, training_classes(cfg))
    print(f"{stats['photos']} photos, {stats['polygons']} draft masks, "
          f"{stats['no_detections']} with nothing found, {stats['failed']} failed -> {args.out}/")


if __name__ == "__main__":
    main()
