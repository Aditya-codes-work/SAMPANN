from pathlib import Path

import yaml

from check_labels import check_dataset, check_line
from common import load_classes

CFG = load_classes()
NAMES = CFG["emitted_classes"] + ["thali"]
GOOD = "0 0.1 0.1 0.5 0.1 0.5 0.5"


def make(root: Path, labels: dict, names=NAMES, layout="cvat"):
    img_dir = root / ("images/train" if layout == "cvat" else "train/images")
    lbl_dir = root / ("labels/train" if layout == "cvat" else "train/labels")
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for stem, text in labels.items():
        (img_dir / f"{stem}.jpg").write_bytes(b"x")
        if text is not None:
            (lbl_dir / f"{stem}.txt").write_text(text)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": {i: n for i, n in enumerate(names)}}))
    return root


def test_line_rules():
    assert check_line(GOOD, 7) is None
    assert "unknown class" in check_line("9 0.1 0.1 0.5 0.1 0.5 0.5", 7)
    assert "box only" in check_line("0 0.5 0.5 0.2 0.2", 7)
    assert "odd" in check_line("0 0.1 0.1 0.5 0.1 0.5", 7)
    assert "fewer than 3" in check_line("0 0.1 0.1", 7)
    assert "outside" in check_line("0 10 10 50 10 50 50", 7)
    assert "zero-area" in check_line("0 0.1 0.1 0.2 0.2 0.3 0.3", 7)


def test_good_dataset_counts(tmp_path):
    rep = check_dataset(make(tmp_path, {"a": GOOD + "\n" + GOOD, "b": "", "c": "3 0.1 0.1 0.5 0.1 0.5 0.5"}), CFG)
    assert rep["errors"] == []
    assert rep["instances_per_class"]["rice"] == 2 and rep["images_per_class"]["rice"] == 1
    assert rep["instances_per_class"][NAMES[3]] == 1
    assert rep["empty_label_files"] == 1


def test_errors_found(tmp_path):
    rep = check_dataset(make(tmp_path, {"a": "0 0.5 0.5 0.2 0.2", "b": None}, layout="split"), CFG)
    text = " ".join(rep["errors"])
    assert "box only" in text and "b.jpg: no label file" in text


def test_misspelt_cvat_label_is_an_error(tmp_path):
    rep = check_dataset(make(tmp_path, {"a": GOOD}, names=["Rice", "dal"]), CFG)
    assert any("not in classes.yaml" in e for e in rep["errors"])


def test_other_order_is_only_a_warning(tmp_path):
    rep = check_dataset(make(tmp_path, {"a": GOOD}, names=list(reversed(NAMES))), CFG)
    assert rep["errors"] == [] and any("order" in w for w in rep["warnings"])
