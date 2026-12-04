import csv

import numpy as np
import pytest

from leftover_signal import (SIGNAL_COLUMNS, STATUS_COLUMNS, find_photos, level_for, load_reference, photo_rows,
                             read_ids, run, write_csv)
from measure_pairs import Detection, measure_image

FOOD = {"rice", "flatbread", "dal_legume", "sabzi", "curd", "other"}
INFO = {"date": "2026-10-17", "meal": "lunch", "plate": "A1", "side": "after"}


def box(y0, y1, x0, x1, h=100, w=100):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_schema_is_exactly_what_brain_reads():
    assert SIGNAL_COLUMNS == ["date", "meal", "photo_id", "cls", "area_frac", "leftover_level",
                              "leftover_share", "conf", "model_version"]


def test_levels():
    assert level_for(0.005, 0.1) == 0
    assert level_for(0.02, 0.1) == 1
    assert level_for(0.05, 0.1) == 2
    assert level_for(0.08, 0.1) == 3
    assert level_for(0.08, None) == ""


def test_thali_scale_share_and_levels():
    dets = [Detection("thali", .95, box(0, 100, 0, 50)),         # 5000 px
            Detection("rice", .9, box(0, 10, 0, 50)),            # 500 px
            Detection("dal_legume", .7, box(50, 60, 0, 20))]     # 200 px
    m = measure_image(dets, FOOD, "thali", (100, 100))
    ref = {("rice", "thali"): 0.2, ("dal_legume", "thali"): 0.05}
    status, rows = photo_rows(INFO, "p1", m, ref, "v2.pt")
    assert status["status"] == "ok" and status["scale_ref"] == "thali" and status["n_classes"] == 2
    r = {x["cls"]: x for x in rows}
    assert r["rice"]["area_frac"] == pytest.approx(0.1) and r["rice"]["leftover_level"] == 2
    assert r["dal_legume"]["area_frac"] == pytest.approx(0.04) and r["dal_legume"]["leftover_level"] == 3
    assert sum(x["leftover_share"] for x in rows) == pytest.approx(1.0)
    assert list(rows[0]) == SIGNAL_COLUMNS


def test_no_thali_uses_image_and_flags_it():
    m = measure_image([Detection("rice", .9, box(0, 10, 0, 100))], FOOD, "thali", (100, 100))
    status, rows = photo_rows(INFO, "p1", m, {("rice", "thali"): 0.2}, "v")
    assert status["scale_ref"] == "image" and rows[0]["area_frac"] == pytest.approx(0.1)
    assert rows[0]["leftover_level"] == ""   # only a thali-scale reference was given


def test_overlap_to_higher_conf_in_signal():
    a = Detection("sabzi", .8, box(0, 10, 0, 60))
    b = Detection("dal_legume", .5, box(0, 10, 40, 100))
    m = measure_image([a, b], FOOD, None, (100, 100))
    _, rows = photo_rows(INFO, "p1", m, {}, "v")
    r = {x["cls"]: x for x in rows}
    assert r["sabzi"]["leftover_share"] == pytest.approx(0.6) and r["dal_legume"]["leftover_share"] == pytest.approx(0.4)


def test_empty_and_failed_photos():
    status, rows = photo_rows(INFO, "p1", measure_image([], FOOD, None, (10, 10)), {}, "v")
    assert status["status"] == "empty" and rows == []
    status, rows = photo_rows(INFO, "p1", None, {}, "v")
    assert status["status"] == "failed" and rows == []


def test_find_photos(tmp_path):
    for n in ["2026-10-17_lunch_A1_after.jpg", "2026-10-17_lunch_A1_before.jpg",
              "2026-10-17_dinner_C9.jpg", "cam_0001.jpg"]:
        (tmp_path / n).write_bytes(b"")
    photos, warns = find_photos(tmp_path)
    assert sorted(p.name for p, _ in photos) == ["2026-10-17_dinner_C9.jpg", "2026-10-17_lunch_A1_after.jpg"]
    assert len(warns) == 2
    photos, _ = find_photos(tmp_path, date="2026-10-18", meal="dinner")
    assert ("cam_0001.jpg", "2026-10-18") in [(p.name, i["date"]) for p, i in photos]


def test_run_with_fake_model_and_append(tmp_path):
    for n in ["2026-10-17_lunch_A1_after.jpg", "2026-10-17_lunch_A2_after.jpg", "2026-10-17_lunch_A3_after.jpg"]:
        (tmp_path / n).write_bytes(b"")

    def fake(img, overlay_dir=None):
        if "A3" in img:
            raise OSError("bad file")
        if "A2" in img:
            return [], (100, 100)
        return [Detection("rice", .9, box(0, 10, 0, 100))], (100, 100)

    photos, _ = find_photos(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    s, rows = run(photos[:2], fake, FOOD, None, {}, "v")
    write_csv(out / "plate_signal.csv", SIGNAL_COLUMNS, rows, append=True)
    write_csv(out / "photo_status.csv", STATUS_COLUMNS, s, append=True)
    s2, rows2 = run(photos, fake, FOOD, None, {}, "v", skip_ids=read_ids(out / "photo_status.csv"))
    write_csv(out / "photo_status.csv", STATUS_COLUMNS, s2, append=True)
    with open(out / "photo_status.csv") as f:
        st = list(csv.DictReader(f))
    assert [r["status"] for r in st] == ["ok", "empty", "failed"]


def test_reference_file_shipped_is_blank(tmp_path):
    from leftover_signal import DEFAULT_REFERENCE
    assert load_reference(DEFAULT_REFERENCE) == {}
    (tmp_path / "r.csv").write_text("cls,scale_ref,normal_area,n_plates,source\nrice,thali,0.2,30,x\nsabzi,image,,0,x\n")
    assert load_reference(tmp_path / "r.csv") == {("rice", "thali"): 0.2}
