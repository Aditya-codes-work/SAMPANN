import numpy as np
import pandas as pd
import pytest

import evaluate
import loaders
import pipeline
from served import menu_match, served_dishes
from split import OUTPUT_COLS, split_meals
from synthetic import plate_waste_ranges, synthetic_plates, synthetic_register
from trends import FLAG_COLS, track

ROOT = loaders.ROOT
DISH_COLS = ["date", "meal", "dish", "visual_class", "est_plate_waste_kg", "method",
                       "n_plates", "scale_ref", "low_sample", "is_synthetic"]
FLAG_COLS_BASE = ["dish", "slot", "period", "avg_waste_kg", "trend", "suggestion", "is_synthetic"]


@pytest.fixture(scope="module")
def cfg():
    return loaders.load_config()


@pytest.fixture(scope="module")
def ref(cfg):
    return pipeline.load_reference(cfg)


@pytest.fixture(scope="module")
def real(cfg):
    return loaders.load_register(ROOT / "data" / "real" / "register.csv")


def test_every_real_register_dish_resolves(cfg, ref, real):
    lookup, aliases, _ = ref
    served = served_dishes(real, lookup, aliases, cfg)
    assert (served["matched_by"] != "unmatched").all(), served[served["matched_by"] == "unmatched"]
    row = served[(served["date"] == "2026-10-12") & (served["meal"] == "lunch") & (served["raw_item"] == "bhaji")]
    assert row["dish"].iloc[0] == "Pav bhaji" and row["emitted_class"].iloc[0] == "sabzi"
    assert served[served["dish"] == "Tea"]["emitted_class"].isna().all()  # drinks are off the thali


def test_special_meal_has_low_menu_match(cfg, ref, real):
    lookup, aliases, _ = ref
    m = menu_match(served_dishes(real, lookup, aliases, cfg), cfg).set_index(["date", "meal"])
    assert m.loc[("2026-10-14", "dinner"), "low_match"]
    assert m["low_match"].sum() == 1


def _toy():
    register = pd.DataFrame([
        {"date": "2026-10-12", "meal": "lunch", "record_type": "plate_waste", "items": "", "kg": 6.0, "is_synthetic": False}])
    served = pd.DataFrame([
        {"date": "2026-10-12", "meal": "lunch", "dish": "Rice A", "emitted_class": "rice"},
        {"date": "2026-10-12", "meal": "lunch", "dish": "Fryums", "emitted_class": "other"},
        {"date": "2026-10-12", "meal": "lunch", "dish": "Jalebi", "emitted_class": "other"},
        {"date": "2026-10-12", "meal": "lunch", "dish": "Curd A", "emitted_class": "curd"}])
    pairs = pd.DataFrame([
        {"pair_id": p, "date": "2026-10-12", "meal": "lunch", "status": s, "scale_ref": "thali",
         "model_version": "t", "is_synthetic": False} for p, s in [("1", "ok"), ("2", "ok"), ("3", "failed")]])
    plates = pd.DataFrame([
        {"pair_id": "1", "date": "2026-10-12", "meal": "lunch", "visual_class": "rice", "area_after": 0.10, "qc_flag": "ok", "is_synthetic": False},
        {"pair_id": "1", "date": "2026-10-12", "meal": "lunch", "visual_class": "other", "area_after": 0.05, "qc_flag": "after_gt_before", "is_synthetic": False},
        {"pair_id": "2", "date": "2026-10-12", "meal": "lunch", "visual_class": "rice", "area_after": 0.05, "qc_flag": "ok", "is_synthetic": False},
        {"pair_id": "2", "date": "2026-10-12", "meal": "lunch", "visual_class": "other", "area_after": 0.90, "qc_flag": "low_conf", "is_synthetic": False},
        {"pair_id": "3", "date": "2026-10-12", "meal": "lunch", "visual_class": "rice", "area_after": 0.90, "qc_flag": "ok", "is_synthetic": False}])
    special = pd.DataFrame(columns=["date", "meal"])
    return register, served, pairs, plates, special


def test_split_by_hand(cfg):
    dw, meals = split_meals(*_toy(), cfg)
    assert list(dw.columns) == OUTPUT_COLS
    d = dw.set_index("visual_class")
    # failed pair 3 and the low_conf row are dropped; after_gt_before row kept: rice 0.15, other 0.05
    assert d.loc["rice", "est_plate_waste_kg"] == pytest.approx(4.5)
    assert d.loc["other", "est_plate_waste_kg"] == pytest.approx(1.5)
    assert d.loc["other", "dish"] == "Fryums; Jalebi"          # grouped, not split evenly
    assert d.loc["curd", "est_plate_waste_kg"] == 0             # served but nothing left
    assert d["n_plates"].eq(2).all() and d["low_sample"].all()
    assert not d["is_synthetic"].any()
    assert dw["est_plate_waste_kg"].sum() == pytest.approx(6.0)


def test_trend_rules(cfg):
    rows = []
    for i in range(6):
        date = f"2026-10-{i + 1:02d}"
        for dish, cls, share in [("Bad", "sabzi", 0.5), ("Rice", "rice", 0.25), ("Roti", "flatbread", 0.25)]:
            rows.append({"date": date, "meal": "dinner", "dish": dish, "visual_class": cls, "share": share,
                         "est_plate_waste_kg": share * 7, "is_special": False, "is_synthetic": True, "low_sample": False})
        rows.append({"date": date, "meal": "dinner", "dish": "Other sabzi", "visual_class": "sabzi", "share": 0.1,
                     "est_plate_waste_kg": 0.7, "is_special": False, "is_synthetic": True, "low_sample": False})
    flags = track(pd.DataFrame(rows), cfg).set_index("dish")
    assert list(flags.reset_index().columns) == FLAG_COLS
    assert flags.loc["Bad", "trend"] == "persistent"
    assert flags.loc["Other sabzi", "trend"] == "normal"
    short = track(pd.DataFrame(rows[:8]), cfg)
    assert (short["trend"] == "insufficient").all()


def test_end_to_end_synthetic(cfg, ref, real, tmp_path):
    lookup, aliases, _ = ref
    rng = np.random.default_rng(0)
    reg = synthetic_register(lookup, plate_waste_ranges(real), cfg, rng)
    served = served_dishes(reg, lookup, aliases, cfg)
    pairs, plates, truth = synthetic_plates(reg, served, cfg, rng)
    for name, df in [("register", reg), ("pairs", pairs), ("plates", plates)]:
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    res = pipeline.run(loaders.load_register(tmp_path / "register.csv"), loaders.load_pairs(tmp_path / "pairs.csv"),
                       loaders.load_plates(tmp_path / "plates.csv", cfg["emitted_classes"]), cfg, tmp_path / "out")
    dw = pd.read_csv(tmp_path / "out" / "dish_plate_waste.csv")
    fl = pd.read_csv(tmp_path / "out" / "dish_flags.csv")
    assert list(dw.columns[:len(DISH_COLS)]) == DISH_COLS
    assert list(fl.columns[:len(FLAG_COLS_BASE)]) == FLAG_COLS_BASE
    assert dw["is_synthetic"].all() and fl["is_synthetic"].all()
    meal_kg = reg[reg.record_type == "plate_waste"].set_index(["date", "meal"])["kg"]
    sums = dw.groupby(["date", "meal"])["est_plate_waste_kg"].sum()
    assert np.allclose(sums.values, meal_kg.loc[sums.index].values, atol=0.02)
    det, _ = evaluate.detection(res["flags"], ["Ghiya kofta", "Dal bukhara"])
    assert (det["trend"] == "persistent").all()


def test_loader_rejects_bad_input(cfg, tmp_path):
    pd.DataFrame([{"pair_id": 1, "date": "2026-10-12", "meal": "lunch", "visual_class": "pizza",
                   "area_before": 0.1, "area_after": 0.0, "leftover_fraction": 0, "confidence": 0.9,
                   "qc_flag": "ok", "is_synthetic": "true"}]).to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(loaders.InputError):
        loaders.load_plates(tmp_path / "p.csv", cfg["emitted_classes"])


def test_class_list_checked_against_shared(cfg, tmp_path):
    shared = tmp_path / "classes.yaml"
    shared.write_text("emitted_classes: [rice, flatbread, dal_legume, sabzi, curd, other]\n")
    loaders.check_classes(cfg, shared)
    shared.write_text("emitted_classes: [rice, flatbread, dal_legume, sabzi, curd, other, sweet]\n")
    with pytest.raises(loaders.InputError):
        loaders.check_classes(cfg, shared)
