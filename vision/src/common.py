"""Small helpers used by the vision scripts."""
from __future__ import annotations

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
