import pytest

from make_reference import build_reference


def test_median_per_class_and_scale():
    pairs = [{"pair_id": "a", "status": "ok", "scale_ref": "thali"},
             {"pair_id": "b", "status": "ok", "scale_ref": "thali"},
             {"pair_id": "c", "status": "ok", "scale_ref": "image"},
             {"pair_id": "d", "status": "failed", "scale_ref": "image"}]
    m = [{"pair_id": "a", "visual_class": "rice", "area_before": "0.2", "qc_flag": "ok"},
         {"pair_id": "b", "visual_class": "rice", "area_before": "0.4", "qc_flag": "ok"},
         {"pair_id": "b", "visual_class": "rice", "area_before": "0.9", "qc_flag": "low_conf"},
         {"pair_id": "c", "visual_class": "rice", "area_before": "0.1", "qc_flag": "ok"},
         {"pair_id": "c", "visual_class": "other", "area_before": "0", "qc_flag": "ok"},
         {"pair_id": "d", "visual_class": "rice", "area_before": "0.5", "qc_flag": "ok"}]
    rows, warns = build_reference(m, pairs, min_n=2)
    r = {(x["cls"], x["scale_ref"]): x for x in rows}
    assert set(r) == {("rice", "thali"), ("rice", "image")}
    assert r[("rice", "thali")]["normal_area"] == pytest.approx(0.3) and r[("rice", "thali")]["n_plates"] == 2
    assert len(warns) == 2 and r[("rice", "thali")]["source"] == "median area_before"


def test_synthetic_input_is_labelled():
    rows, _ = build_reference([{"pair_id": "a", "visual_class": "rice", "area_before": "0.2", "qc_flag": "ok",
                                "is_synthetic": "true"}], [{"pair_id": "a", "status": "ok", "scale_ref": "thali"}])
    assert rows[0]["source"].startswith("SYNTHETIC")
