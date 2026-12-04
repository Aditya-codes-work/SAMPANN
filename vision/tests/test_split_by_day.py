import csv

import pytest
import yaml

from common import load_classes
from split_by_day import remap_text, split_dataset

CFG = load_classes()
NAMES = CFG["emitted_classes"] + ["thali"]
POLY = " 0.1 0.1 0.5 0.1 0.5 0.5"


def make_export(root, photos, names):
    (root / "images/train").mkdir(parents=True)
    (root / "labels/train").mkdir(parents=True)
    for stem, cid in photos.items():
        (root / "images/train" / f"{stem}.jpg").write_bytes(stem.encode())
        (root / "labels/train" / f"{stem}.txt").write_text(f"{cid}{POLY}\n")
    (root / "data.yaml").write_text(yaml.safe_dump({"names": {i: n for i, n in enumerate(names)}}))
    return root


def mess_photos(days, plates=2):
    out = {}
    for d in days:
        for meal in ("lunch", "dinner"):
            for p in range(plates):
                for side in ("before", "after"):
                    out[f"{d}_{meal}_A{p}_{side}"] = 0
    return out


DAYS = ["2026-10-17", "2026-10-18", "2026-10-19", "2026-10-20", "2026-10-21"]


def make_web(root):
    (root / "train/images").mkdir(parents=True)
    (root / "train/labels").mkdir(parents=True)
    (root / "test/images").mkdir(parents=True)
    (root / "test/labels").mkdir(parents=True)
    for s in ("train", "test"):
        (root / s / "images" / f"web_{s}.jpg").write_bytes(f"web{s}".encode())
        (root / s / "labels" / f"web_{s}.txt").write_text(f"1{POLY}\n")
    (root / "data.yaml").write_text(yaml.safe_dump({"names": CFG["emitted_classes"]}))
    return root


def read_manifest(out):
    with open(out / "split_manifest.csv") as f:
        return list(csv.DictReader(f))


def test_whole_days_and_web_in_train_only(tmp_path):
    mess = make_export(tmp_path / "mess", mess_photos(DAYS), NAMES)
    web = make_web(tmp_path / "web")
    out = tmp_path / "final"
    rep = split_dataset([mess], web, out, CFG, test_units=["2026-10-21"], val_units=["2026-10-20"])
    rows = read_manifest(out)
    split_of_day = {}
    for r in rows:
        if r["source"] == "mess":
            split_of_day.setdefault(r["date"], set()).add(r["split"])
        else:
            assert r["split"] == "train_web_mess+train_web_only"
    assert all(len(s) == 1 for s in split_of_day.values())
    assert split_of_day["2026-10-21"] == {"test"} and split_of_day["2026-10-20"] == {"valid"}
    assert len(list((out / "train_web_only/images").iterdir())) == 2
    assert len(list((out / "test/images").iterdir())) == 8
    for y in ("data_web_mess.yaml", "data_web_only.yaml"):
        d = yaml.safe_load((out / y).read_text())
        assert d["val"] == "valid/images" and d["test"] == "test/images" and d["names"] == NAMES
    assert rep["test"] == ["2026-10-21"]


def test_random_days_never_cross(tmp_path):
    mess = make_export(tmp_path / "mess", mess_photos(DAYS), NAMES)
    out = tmp_path / "final"
    rep = split_dataset([mess], None, out, CFG, seed=3)
    assert len(rep["test"]) == 1 and len(rep["valid"]) == 1 and not set(rep["test"]) & set(rep["valid"])
    assert (out / "data_mess_only.yaml").exists()
    plates = {}
    for r in read_manifest(out):
        plates.setdefault((r["date"], r["meal"], r["plate"]), set()).add(r["split"])
    assert all(len(s) == 1 for s in plates.values())


def test_labels_remapped_by_name():
    assert remap_text(f"0{POLY}\n", ["sabzi"], NAMES) == f"{NAMES.index('sabzi')}{POLY}\n"
    with pytest.raises(ValueError):
        remap_text(f"0{POLY}\n", ["pizza"], NAMES)


def test_cvat_order_fixed_in_output(tmp_path):
    mess = make_export(tmp_path / "mess", mess_photos(DAYS[:3], plates=1), ["thali", "curd"])
    out = tmp_path / "final"
    split_dataset([mess], None, out, CFG, test_units=[DAYS[2]], val_units=[DAYS[1]])
    lbl = next((out / "test/labels").iterdir()).read_text()
    assert lbl.startswith(f"{NAMES.index('thali')} ")


def test_bad_names_stop_unless_skipped(tmp_path):
    photos = mess_photos(DAYS[:3], plates=1)
    photos["IMG-20261017-WA0001"] = 0
    mess = make_export(tmp_path / "mess", photos, NAMES)
    with pytest.raises(ValueError, match="names we can't read"):
        split_dataset([mess], None, tmp_path / "a", CFG)
    rep = split_dataset([mess], None, tmp_path / "b", CFG, skip_bad_names=True)
    assert rep["skipped_bad_names"] == ["IMG-20261017-WA0001.jpg"]


def test_exact_copy_of_test_photo_dropped_from_train(tmp_path):
    photos = mess_photos(DAYS[:3], plates=1)
    mess = make_export(tmp_path / "mess", photos, NAMES)
    # same bytes as a test photo, saved under a train-day name
    (mess / "images/train/2026-10-17_lunch_Z9_after.jpg").write_bytes(b"2026-10-19_lunch_A0_after")
    (mess / "labels/train/2026-10-17_lunch_Z9_after.txt").write_text(f"0{POLY}\n")
    rep = split_dataset([mess], None, tmp_path / "out", CFG, test_units=[DAYS[2]], val_units=[DAYS[1]])
    assert rep["dropped_from_train_as_exact_copies_of_held_out"] == ["2026-10-17_lunch_Z9_after.jpg"]


def test_plate_unit_with_one_day(tmp_path):
    mess = make_export(tmp_path / "mess", mess_photos(DAYS[:1], plates=5), NAMES)
    rep = split_dataset([mess], None, tmp_path / "out", CFG, unit="plate")
    assert rep["unit"] == "plate" and rep["test"] and rep["valid"]
    with pytest.raises(ValueError, match="groups"):
        split_dataset([mess], None, tmp_path / "out2", CFG, unit="day")


def test_unknown_held_out_day(tmp_path):
    mess = make_export(tmp_path / "mess", mess_photos(DAYS[:3], plates=1), NAMES)
    with pytest.raises(ValueError, match="not in the data"):
        split_dataset([mess], None, tmp_path / "out", CFG, test_units=["2030-01-01"], val_units=[DAYS[0]])
