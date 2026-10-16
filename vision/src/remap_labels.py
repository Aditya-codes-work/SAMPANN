"""Map the old 7 Roboflow classes to the classes in classes.yaml.

Writes a new copy of the YOLO dataset with relabelled .txt files and a fixed
data.yaml. Images left with no labels are kept as background.

Box-only lines are dropped by default: if a dataset mixes boxes and polygons,
Ultralytics trains it as detection and ignores the polygons (that was the
"len(segments) = 2936, len(boxes) = 2956" warning in the old training log).

    python src/remap_labels.py --src data/finallldataset --dst data/remapped
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from common import SPLITS, label_path_for, list_images, load_classes, read_data_yaml, write_data_yaml


def build_index_map(old_names: list[str], cfg: dict) -> dict[int, int | None]:
    new_names = cfg["emitted_classes"]
    mapping = cfg["legacy_mapping"]
    index_map: dict[int, int | None] = {}
    for i, name in enumerate(old_names):
        if name not in mapping:
            raise ValueError(f"class '{name}' in data.yaml has no entry in legacy_mapping")
        target = mapping[name]
        index_map[i] = None if target is None else new_names.index(target)
    return index_map


def remap_label_text(
    text: str, index_map: dict[int, int | None], drop_boxes: bool = True
) -> tuple[str, Counter, int, int]:
    """Returns (new text, kept count per class, lines dropped by mapping, box lines dropped)."""
    out, kept, dropped, boxes = [], Counter(), 0, 0
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if drop_boxes and len(parts) == 5:
            boxes += 1
            continue
        old = int(float(parts[0]))
        if old not in index_map:
            raise ValueError(f"label class index {old} is not in data.yaml")
        new = index_map[old]
        if new is None:
            dropped += 1
            continue
        out.append(" ".join([str(new)] + parts[1:]))
        kept[new] += 1
    return ("\n".join(out) + "\n") if out else "", kept, dropped, boxes


def remap_dataset(src: Path, dst: Path, classes_path: Path | None = None, drop_boxes: bool = True) -> dict:
    cfg = load_classes(classes_path)
    old_names = read_data_yaml(src)
    index_map = build_index_map(old_names, cfg)
    new_names = cfg["emitted_classes"]
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; choose a new folder")

    report = {"old_names": old_names, "new_names": new_names, "splits": {}}
    for split in SPLITS:
        images = list_images(src / split / "images")
        if not images:
            continue
        (dst / split / "images").mkdir(parents=True)
        (dst / split / "labels").mkdir(parents=True)
        kept_total, dropped_total, boxes_dropped, empty = Counter(), 0, 0, 0
        polygon_lines = box_lines = 0
        for img in images:
            shutil.copy2(img, dst / split / "images" / img.name)
            lbl = label_path_for(img)
            text = lbl.read_text() if lbl.exists() else ""
            new_text, kept, dropped, boxes = remap_label_text(text, index_map, drop_boxes)
            boxes_dropped += boxes
            for line in new_text.splitlines():
                n = len(line.split()) - 1
                if n == 4:
                    box_lines += 1
                else:
                    polygon_lines += 1
            (dst / split / "labels" / (img.stem + ".txt")).write_text(new_text)
            kept_total.update(kept)
            dropped_total += dropped
            empty += not new_text
        report["splits"][split] = {
            "images": len(images),
            "instances_per_class": {new_names[k]: v for k, v in sorted(kept_total.items())},
            "dropped_lines": dropped_total,
            "images_with_no_labels": empty,
            "polygon_lines": polygon_lines,
            "box_only_lines_kept": box_lines,
            "box_only_lines_dropped": boxes_dropped,
        }
    write_data_yaml(dst, new_names)
    (dst / "remap_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="original YOLO dataset folder (has data.yaml)")
    ap.add_argument("--dst", required=True, type=Path, help="new folder to write (must not exist)")
    ap.add_argument("--classes", type=Path, default=None, help="default: ../classes.yaml")
    ap.add_argument("--box-lines", choices=["drop", "keep"], default="drop",
                    help="what to do with box-only label lines (default: drop)")
    args = ap.parse_args()
    report = remap_dataset(args.src, args.dst, args.classes, drop_boxes=args.box_lines == "drop")
    print(json.dumps(report, indent=2))
    dropped = sum(s["box_only_lines_dropped"] for s in report["splits"].values())
    if dropped:
        print(f"dropped {dropped} box-only label lines")


if __name__ == "__main__":
    main()
