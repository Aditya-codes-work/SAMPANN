import csv

import numpy as np
import pytest

from measure_pairs import (MEASURE_COLUMNS, PAIRS_COLUMNS, Detection, Pair, build_row, measure_image,
                           pairs_from_folder, read_manifest, rows_for_pair, run, write_outputs)

FOOD = {"rice", "flatbread", "dal_legume", "sabzi", "curd", "other"}
P = Pair("2026-10-17_lunch_P001", "2026-10-17", "lunch", "b.jpg", "a.jpg")


def box(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_overlapping_masks_of_one_class_counted_once():
    d = [Detection("rice", 0.9, box(10, 10, 0, 5, 0, 5)), Detection("rice", 0.7, box(10, 10, 0, 5, 0, 5))]
    m = measure_image(d, FOOD, "thali", (10, 10))
    assert m.food_px["rice"] == 25 and m.confs["rice"] == [0.9, 0.7]


def test_thali_scale_and_row_rules():
    th = box(100, 100, 0, 100, 0, 50)  # 5000 px thali
    before = measure_image([Detection("thali", .9, th), Detection("rice", .9, box(100, 100, 0, 10, 0, 50)),
                            Detection("dal_legume", .8, box(100, 100, 50, 60, 0, 10))], FOOD, "thali", (100, 100))
    after = measure_image([Detection("thali", .9, th), Detection("rice", .9, box(100, 100, 0, 5, 0, 50)),
                           Detection("other", .9, box(100, 100, 90, 92, 0, 10))], FOOD, "thali", (100, 100))
    s, rows = rows_for_pair(P, before, after, "best.pt")
    assert s["status"] == "ok" and s["scale_ref"] == "thali"
    r = {x["visual_class"]: x for x in rows}
    assert r["rice"]["area_before"] == pytest.approx(0.1) and r["rice"]["leftover_fraction"] == pytest.approx(0.5)
    assert r["dal_legume"]["area_after"] == 0 and r["dal_legume"]["leftover_fraction"] == 0  # fully eaten: a row
    assert r["other"]["area_before"] == 0 and r["other"]["leftover_fraction"] == ""          # after-only
    assert set(r) == {"rice", "dal_legume", "other"}                                        # absent: no row


def test_image_scale_when_no_thali_in_either_photo():
    b = measure_image([Detection("rice", .9, box(10, 10, 0, 5, 0, 10))], FOOD, "thali", (10, 10))
    a = measure_image([Detection("thali", .9, box(10, 10, 0, 10, 0, 10))], FOOD, "thali", (10, 10))
    s, rows = rows_for_pair(P, b, a, "m")
    assert s["scale_ref"] == "image" and rows[0]["area_before"] == pytest.approx(0.5)


def test_failed_when_no_food_before_or_unreadable():
    empty = measure_image([], FOOD, None, (10, 10))
    assert rows_for_pair(P, empty, empty, "m")[0]["status"] == "failed"
    status, rows = rows_for_pair(P, None, empty, "m")
    assert status["status"] == "failed" and rows == []


def test_qc_flags_and_raw_fraction():
    base = {"pair_id": "x", "date": "d", "meal": "lunch", "is_synthetic": "false"}
    assert build_row(base, "rice", 0.1, 0.12, 0.9)["qc_flag"] == "after_gt_before"
    assert build_row(base, "rice", 0.1, 0.12, 0.9)["leftover_fraction"] == pytest.approx(1.2)  # not clipped
    assert build_row(base, "rice", 0.1, 0.12, 0.3)["qc_flag"] == "low_conf"
    assert build_row(base, "rice", 0.1, 0.05, 0.9)["qc_flag"] == "ok"


def test_pairs_from_folder(tmp_path):
    for n in ["2026-10-17_lunch_P001_before.jpg", "2026-10-17_lunch_P001_after.jpg",
              "2026-10-17_dinner_P002_before.jpg", "IMG-123.jpg"]:
        (tmp_path / n).write_bytes(b"")
    pairs, warns = pairs_from_folder(tmp_path)
    assert [p.pair_id for p in pairs] == ["2026-10-17_lunch_P001"] and len(warns) == 2


def test_manifest_and_end_to_end_with_fake_segmenter(tmp_path):
    (tmp_path / "plate_pairs.csv").write_text(
        "pair_id,date,meal,before_img,after_img,is_synthetic\n"
        "P1,2026-10-17,Lunch,b1.jpg,a1.jpg,false\nP2,2026-10-17,lunch,b2.jpg,missing.jpg,false\n")
    pairs = read_manifest(tmp_path / "plate_pairs.csv")
    assert pairs[0].meal == "lunch"

    def fake(img, overlay_dir=None):
        if img.endswith("missing.jpg"):
            raise FileNotFoundError(img)
        frac = 6 if "b" in img.split("/")[-1] else 3
        return [Detection("rice", .9, box(10, 10, 0, frac, 0, 10))], (10, 10)

    s, m = run(pairs, fake, FOOD, None, "fake.pt", 0.5)
    write_outputs(tmp_path / "out", s, m)
    with open(tmp_path / "out/pairs_processed.csv") as f:
        rows = list(csv.DictReader(f))
        assert list(rows[0]) == PAIRS_COLUMNS and [r["status"] for r in rows] == ["ok", "failed"]
    with open(tmp_path / "out/plate_measurements.csv") as f:
        rows = list(csv.DictReader(f))
        assert list(rows[0]) == MEASURE_COLUMNS and float(rows[0]["leftover_fraction"]) == pytest.approx(0.5)
