from pathlib import Path

import pytest
import yaml
from PIL import Image

from common import load_classes
from remap_labels import build_index_map, remap_dataset, remap_label_text

OLD = ["chapati", "daal", "dahi", "food-images", "miscellaneous", "rice", "sabzi"]
POLY = "0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5"


def test_index_map_matches_classes_yaml():
    m = build_index_map(OLD, load_classes())
    new = load_classes()["emitted_classes"]
    assert [None if v is None else new[v] for v in m.values()] == [
        "flatbread", "dal_legume", "curd", None, "other", "rice", "sabzi"]


def test_remap_line_drops_food_images_and_boxes():
    m = build_index_map(OLD, load_classes())
    text = f"0 {POLY}\n3 {POLY}\n5 0.5 0.5 0.2 0.2\n6 {POLY}\n"
    out, kept, dropped, boxes = remap_label_text(text, m)
    lines = out.splitlines()
    assert [l.split()[0] for l in lines] == ["1", "3"]  # flatbread, sabzi
    assert dropped == 1 and boxes == 1


def test_unknown_class_index_raises():
    with pytest.raises(ValueError):
        remap_label_text(f"9 {POLY}", build_index_map(OLD, load_classes()))


def _make_dataset(root: Path):
    (root).mkdir()
    yaml.safe_dump({"nc": 7, "names": OLD}, open(root / "data.yaml", "w"))
    for split, files in {"train": {"a": f"0 {POLY}\n", "bg": ""}, "test": {"c": f"3 {POLY}\n"}}.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for name, txt in files.items():
            Image.new("RGB", (32, 32)).save(root / split / "images" / f"{name}.jpg")
            (root / split / "labels" / f"{name}.txt").write_text(txt)


def test_remap_dataset_keeps_background_and_fixes_yaml(tmp_path):
    _make_dataset(tmp_path / "src")
    rep = remap_dataset(tmp_path / "src", tmp_path / "dst")
    y = yaml.safe_load(open(tmp_path / "dst" / "data.yaml"))
    assert y["nc"] == 6 and y["names"] == load_classes()["emitted_classes"]
    assert (tmp_path / "dst/train/images/bg.jpg").exists()  # background kept
    assert (tmp_path / "dst/test/images/c.jpg").exists()    # image kept even though its only label was dropped
    assert rep["splits"]["test"]["images_with_no_labels"] == 1
