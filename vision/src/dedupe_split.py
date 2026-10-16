"""Group augmented copies of the same photo and re-split the dataset by group.

The Roboflow export has augmented copies of one photo spread across train and
test, which inflates the test score. Copies are grouped by the file name before
".rf." and by a pHash of the image centre that also matches mirrored/rotated
copies. Then groups are split 70/15/15. Train keeps every copy; valid and test
keep one image per group.

    python src/dedupe_split.py --src data/remapped --dst data/clean
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

from common import SPLITS, label_path_for, list_images, read_data_yaml, write_data_yaml

_RF = re.compile(r"\.rf\.[0-9a-f]+$", re.IGNORECASE)


def source_stem(path: Path) -> str:
    """'IMG-1_jpg.rf.abc123.jpg' -> 'IMG-1_jpg'. Files without '.rf.' keep their stem."""
    return _RF.sub("", path.stem)


def _center_crop(img: Image.Image, frac: float = 0.6) -> Image.Image:
    # centre square, stays clear of the black corners after rotation
    w, h = img.size
    side = int(min(w, h) * frac)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def rotation_hashes(path: Path, angle_step: int = 10) -> np.ndarray:
    """pHash of the centre crop for every mirror/rotation, as uint64. Index 0 is the original.

    Plain pHash missed a rotated copy in our samples (distance 20); this gets 4.
    """
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    img.thumbnail((256, 256))
    variants = []
    for flip in (False, True):
        base = ImageOps.mirror(img) if flip else img
        for angle in range(0, 360, angle_step):
            h = imagehash.phash(_center_crop(base.rotate(angle, resample=Image.BILINEAR)))
            variants.append(int(str(h), 16))
    return np.array(variants, dtype=np.uint64)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.array([bin(int(v)).count("1") for v in x.ravel()]).reshape(x.shape)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def group_images(images: list[Path], hamming: int = 8, use_hash: bool = True,
                 angle_step: int = 10, workers: int | None = None) -> list[int]:
    """Group id per image: same stem or close rotated/mirrored hash = same group."""
    n = len(images)
    uf = _UnionFind(n)
    first_by_stem: dict[str, int] = {}
    for i, p in enumerate(images):
        s = source_stem(p)
        if s in first_by_stem:
            uf.union(first_by_stem[s], i)
        else:
            first_by_stem[s] = i
    if use_hash and n > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            H = np.stack(list(ex.map(partial(rotation_hashes, angle_step=angle_step), images, chunksize=16)))
        ident = H[:, 0]
        for i in range(n - 1):
            d_ij = _popcount(np.bitwise_xor(H[i + 1:], ident[i])).min(axis=1)
            d_ji = _popcount(np.bitwise_xor(H[i][None, :], ident[i + 1:, None])).min(axis=1)
            for j in np.nonzero(np.minimum(d_ij, d_ji) <= hamming)[0]:
                uf.union(i, i + 1 + int(j))
    roots = [uf.find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots]


def assign_splits(n_groups: int, ratios=(0.70, 0.15, 0.15), seed: int = 42) -> dict[int, str]:
    order = list(range(n_groups))
    random.Random(seed).shuffle(order)
    n_test = round(n_groups * ratios[2])
    n_val = round(n_groups * ratios[1])
    out = {}
    for k, g in enumerate(order):
        out[g] = "test" if k < n_test else "valid" if k < n_test + n_val else "train"
    return out


def dedupe_split(src: Path, dst: Path, ratios=(0.70, 0.15, 0.15), seed: int = 42,
                 hamming: int = 8, use_hash: bool = True) -> dict:
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; choose a new folder")
    names = read_data_yaml(src)
    images, orig_split = [], []
    for split in SPLITS:
        for p in list_images(src / split / "images"):
            images.append(p)
            orig_split.append(split)
    if not images:
        raise FileNotFoundError(f"no images under {src}/<split>/images")

    groups = group_images(images, hamming=hamming, use_hash=use_hash)
    members: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)

    leak = sum(1 for idx in members.values() if len({orig_split[i] for i in idx}) > 1)
    dup_in_eval = sum(
        1 for idx in members.values()
        for s in ("valid", "test") if sum(orig_split[i] == s for i in idx) > 1
    )

    split_of = assign_splits(len(members), ratios, seed)
    counts = {s: {"groups": 0, "images": 0} for s in SPLITS}
    for g, idx in members.items():
        s = split_of[g]
        keep = idx if s == "train" else [min(idx, key=lambda i: images[i].name)]
        counts[s]["groups"] += 1
        counts[s]["images"] += len(keep)
        (dst / s / "images").mkdir(parents=True, exist_ok=True)
        (dst / s / "labels").mkdir(parents=True, exist_ok=True)
        for i in keep:
            img = images[i]
            # prefix so same-named files from different splits don't overwrite each other
            name = f"{orig_split[i]}__{img.name}"
            shutil.copy2(img, dst / s / "images" / name)
            lbl = label_path_for(img)
            (dst / s / "labels" / (Path(name).stem + ".txt")).write_text(lbl.read_text() if lbl.exists() else "")
    write_data_yaml(dst, names)

    report = {
        "images_in": len(images),
        "distinct_groups": len(members),
        "groups_with_copies": sum(len(v) > 1 for v in members.values()),
        "groups_crossing_original_splits": leak,
        "original_valid_or_test_with_repeated_photo": dup_in_eval,
        "new_split": counts,
        "settings": {"ratios": list(ratios), "seed": seed, "hamming": hamming, "phash": use_hash},
    }
    (dst / "split_report.json").write_text(json.dumps(report, indent=2))
    with open(dst / "groups.csv", "w") as f:
        f.write("image,original_split,group,new_split\n")
        for i, p in enumerate(images):
            f.write(f"{p.name},{orig_split[i]},{groups[i]},{split_of[groups[i]]}\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="remapped YOLO dataset (output of remap_labels.py)")
    ap.add_argument("--dst", required=True, type=Path, help="new folder to write (must not exist)")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hamming", type=int, default=8, help="max pHash bit difference to call two images the same photo")
    ap.add_argument("--no-phash", action="store_true", help="group by file name stem only (fast)")
    args = ap.parse_args()
    if abs(sum(args.ratios) - 1) > 1e-6:
        ap.error("ratios must sum to 1")
    report = dedupe_split(args.src, args.dst, tuple(args.ratios), args.seed, args.hamming, not args.no_phash)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
