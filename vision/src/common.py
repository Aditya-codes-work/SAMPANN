"""Small helpers used by the vision scripts."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

MODULE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CLASSES = MODULE_DIR.parent / "classes.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def load_classes(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CLASSES
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in ("emitted_classes", "legacy_mapping"):
        if key not in cfg:
            raise ValueError(f"{path} is missing '{key}'")
    unknown = {v for v in cfg["legacy_mapping"].values() if v is not None} - set(cfg["emitted_classes"])
    if unknown:
        raise ValueError(f"legacy_mapping points to classes not in emitted_classes: {sorted(unknown)}")
    return cfg


def read_data_yaml(dataset_dir: Path) -> list[str]:
    with open(dataset_dir / "data.yaml") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


def write_data_yaml(dataset_dir: Path, names: list[str]) -> None:
    data = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": list(names),
    }
    with open(dataset_dir / "data.yaml", "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def label_path_for(image: Path) -> Path:
    # <split>/images/x.jpg -> <split>/labels/x.txt
    return image.parent.parent / "labels" / (image.stem + ".txt")


# 2026-10-17_lunch_A017_after.jpg -> date, meal, plate, side. side is optional
# so live after-only photos can be named 2026-10-17_lunch_A017.jpg
MEALS = ("breakfast", "lunch", "dinner")
_PHOTO_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_([a-z]+)_([A-Za-z0-9-]+?)(?:_(before|after))?$")


def parse_photo_name(stem: str) -> dict | None:
    m = _PHOTO_NAME.match(stem)
    if not m or m.group(2) not in MEALS:
        return None
    date, meal, plate, side = m.groups()
    return {"date": date, "meal": meal, "plate": plate, "side": side}


def training_classes(cfg: dict) -> list[str]:
    # food classes in classes.yaml order, then thali last
    names = list(cfg["emitted_classes"])
    scale = cfg.get("scale_reference_class")
    if scale and scale not in names:
        names.append(scale)
    return names


def find_image_label_dirs(root: Path) -> list[tuple[Path, Path]]:
    """(images dir, labels dir) pairs for both layouts we see:
    CVAT export  -> images/train, labels/train
    our splits   -> train/images, train/labels
    """
    pairs = []
    for img_dir in sorted(root.rglob("*")):
        if not img_dir.is_dir():
            continue
        if img_dir.name == "images":
            pairs.append((img_dir, img_dir.parent / "labels"))
        elif img_dir.parent.name == "images":
            pairs.append((img_dir, img_dir.parent.parent / "labels" / img_dir.name))
    # a folder like images/ that only holds subfolders is not itself an image folder
    return [(i, l) for i, l in pairs if list_images(i)]
