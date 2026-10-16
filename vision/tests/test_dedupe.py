from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from dedupe_split import assign_splits, dedupe_split, group_images, source_stem


def _img(path: Path, seed: int):
    """Smooth random picture (blobs), closer to a photo than pixel noise."""
    rng = np.random.default_rng(seed)
    arr = (rng.random((6, 6, 3)) * 255).astype("uint8")
    Image.fromarray(arr).resize((256, 256), Image.BICUBIC).save(path)


def test_source_stem():
    assert source_stem(Path("IMG-20250703-WA0064_jpg.rf.3f2a9c.jpg")) == "IMG-20250703-WA0064_jpg"
    assert source_stem(Path("plain.jpg")) == "plain"


def test_groups_by_stem_and_by_flipped_hash(tmp_path):
    _img(tmp_path / "a_jpg.rf.111.jpg", 1)
    _img(tmp_path / "a_jpg.rf.222.jpg", 2)        # same stem, different pixels
    _img(tmp_path / "b.jpg", 3)
    ImageOps.mirror(Image.open(tmp_path / "b.jpg")).save(tmp_path / "b_flipped_other_name.jpg")
    Image.open(tmp_path / "b.jpg").rotate(37).save(tmp_path / "b_rot37_black_corners.jpg")
    _img(tmp_path / "c.jpg", 4)
    imgs = sorted(tmp_path.iterdir())
    g = dict(zip([p.name for p in imgs], group_images(imgs)))
    assert g["a_jpg.rf.111.jpg"] == g["a_jpg.rf.222.jpg"]
    assert g["b.jpg"] == g["b_flipped_other_name.jpg"] == g["b_rot37_black_corners.jpg"]
    assert len({g["a_jpg.rf.111.jpg"], g["b.jpg"], g["c.jpg"]}) == 3


def test_assign_splits_ratio():
    s = assign_splits(100)
    assert sum(v == "test" for v in s.values()) == 15 and sum(v == "valid" for v in s.values()) == 15


def test_no_group_crosses_new_splits_and_eval_has_one_copy(tmp_path):
    src = tmp_path / "src"
    yaml.safe_dump({"nc": 1, "names": ["rice"]}, open((src.mkdir() or src) / "data.yaml", "w"))
    k = 0
    for split in ("train", "valid", "test"):
        (src / split / "images").mkdir(parents=True)
        (src / split / "labels").mkdir(parents=True)
    for photo in range(20):
        for copy in range(3):
            split = ["train", "train", "test"][copy]  # copies leak into test, like the Roboflow export
            name = f"p{photo}_jpg.rf.{copy}"
            _img(src / split / "images" / f"{name}.jpg", 100 + k)
            (src / split / "labels" / f"{name}.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n")
            k += 1
    rep = dedupe_split(src, tmp_path / "dst", use_hash=False)  # stem grouping only
    assert rep["distinct_groups"] == 20 and rep["groups_crossing_original_splits"] == 20
    rows = [l.split(",") for l in (tmp_path / "dst/groups.csv").read_text().splitlines()[1:]]
    split_by_group = {}
    for _, _, g, s in rows:
        assert split_by_group.setdefault(g, s) == s
    for s in ("valid", "test"):
        n_img = len(list((tmp_path / "dst" / s / "images").iterdir()))
        assert n_img == rep["new_split"][s]["groups"]
