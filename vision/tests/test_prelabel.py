import zipfile

import numpy as np
import yaml
from PIL import Image

from common import load_classes, parse_photo_name
from measure_pairs import Detection
from prelabel import label_lines, load_upright, mask_to_polygons, name_to_id, resolve_overlaps, run, write_zip

CFG = load_classes()


def square(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_parse_photo_name():
    assert parse_photo_name("2026-10-17_lunch_A017_after") == {"date": "2026-10-17", "meal": "lunch",
                                                               "plate": "A017", "side": "after"}
    assert parse_photo_name("2026-10-17_dinner_B3")["side"] is None
    assert parse_photo_name("IMG-20261017-WA0001") is None
    assert parse_photo_name("2026-10-17_snack_A1_after") is None


def test_square_mask_gives_one_polygon_in_0_1():
    polys = mask_to_polygons(square(100, 200, 10, 60, 20, 120))
    assert len(polys) == 1
    xs, ys = polys[0][0::2], polys[0][1::2]
    assert min(xs) == 0.1 and min(ys) == 0.1
    assert max(xs) < 0.61 and max(ys) < 0.6


def test_tiny_blobs_dropped():
    assert mask_to_polygons(square(100, 100, 0, 3, 0, 3), min_area_px=50) == []


def test_overlap_goes_to_higher_conf():
    a = Detection("sabzi", 0.8, square(10, 10, 0, 10, 0, 6))
    b = Detection("dal_legume", 0.5, square(10, 10, 0, 10, 4, 10))
    out = {d.cls: d.mask.sum() for d in resolve_overlaps([a, b])}
    assert out == {"sabzi": 60, "dal_legume": 40}


def test_old_model_names_are_mapped():
    ids, unused = name_to_id(["chapati", "daal", "rice", "food-images", "thali"], CFG)
    names = CFG["emitted_classes"] + ["thali"]
    assert names[ids["chapati"]] == "flatbread" and names[ids["daal"]] == "dal_legume"
    assert ids["thali"] == len(names) - 1
    assert unused == ["food-images"]


def test_label_lines_skip_unknown_class():
    ids, _ = name_to_id(["rice"], CFG)
    lines = label_lines([Detection("rice", .9, square(50, 50, 5, 30, 5, 30)),
                         Detection("pizza", .9, square(50, 50, 30, 45, 30, 45))], ids)
    assert len(lines) == 1 and lines[0].startswith(f"{CFG['emitted_classes'].index('rice')} ")


def test_exif_rotation_applied_and_resized(tmp_path):
    img = Image.new("RGB", (400, 200), "white")
    exif = img.getexif()
    exif[274] = 6  # rotate 90 on display
    img.save(tmp_path / "x.jpg", exif=exif)
    up = load_upright(tmp_path / "x.jpg", max_side=100)
    assert up.size == (50, 100)


def test_run_and_zip_layout(tmp_path):
    for n in ["2026-10-17_lunch_A1_before.jpg", "2026-10-17_lunch_A1_after.png"]:
        Image.new("RGB", (64, 48), "white").save(tmp_path / n)

    def fake(arr, overlay_dir=None):
        h, w = arr.shape[:2]
        return [Detection("rice", .9, square(h, w, 5, 30, 5, 40))], (h, w)

    ids, _ = name_to_id(["rice"], CFG)
    photos = sorted(tmp_path.glob("*.*"))
    items, stats = run(photos, fake, ids)
    assert stats["photos"] == 2 and stats["polygons"] == 2
    write_zip(tmp_path / "out" / "with.zip", items, CFG["emitted_classes"] + ["thali"])
    with zipfile.ZipFile(tmp_path / "out" / "with.zip") as z:
        files = set(z.namelist())
        assert {"data.yaml", "train.txt", "images/train/2026-10-17_lunch_A1_after.jpg",
                "labels/train/2026-10-17_lunch_A1_after.txt"} <= files
        data = yaml.safe_load(z.read("data.yaml"))
        assert data["names"][0] == CFG["emitted_classes"][0] and data["names"][6] == "thali"


def test_labels_only_zip(tmp_path):
    write_zip(tmp_path / "l.zip", [("a.jpg", None, ["0 0.1 0.1 0.5 0.1 0.5 0.5"])], ["rice"])
    with zipfile.ZipFile(tmp_path / "l.zip") as z:
        assert sorted(z.namelist()) == ["data.yaml", "labels/train/a.txt", "train.txt"]
