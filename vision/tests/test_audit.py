import numpy as np
import pytest

from audit_check import agreement, join, ranks, report_md, spearman


def test_ranks_with_ties():
    assert list(ranks(np.array([10.0, 20.0, 20.0, 5.0]))) == [1.0, 2.5, 2.5, 0.0]


def test_spearman_known_values():
    x = np.array([1.0, 2, 3, 4, 5])
    assert spearman(x, x ** 3) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    # worked by hand: d = [0, 0, -1, 1, 0], rho = 1 - 6*2/(5*24) = 0.9
    assert spearman(x, np.array([1.0, 2, 4, 3, 5])) == pytest.approx(0.9)


STATUS = [
    {"photo_id": "p1", "status": "ok", "scale_ref": "thali", "n_classes": "2"},
    {"photo_id": "p2", "status": "empty", "scale_ref": "thali", "n_classes": "0"},
    {"photo_id": "p3", "status": "ok", "scale_ref": "image", "n_classes": "1"},
    {"photo_id": "p4", "status": "failed", "scale_ref": "", "n_classes": "0"},
]
SIGNAL = [
    {"photo_id": "p1", "area_frac": "0.1", "leftover_level": "2"},
    {"photo_id": "p1", "area_frac": "0.05", "leftover_level": "1"},
    {"photo_id": "p3", "area_frac": "0.02", "leftover_level": ""},
]


def audit(pid, w, t=""):
    return {"date": "2026-10-17", "meal": "lunch", "photo_id": pid, "weight_g": str(w), "thali_g": t}


def test_join():
    rows, problems = join([audit("p1.jpg", 600), audit("p2", 405), audit("p3", 450, "400"),
                           audit("p4", 500), audit("p9", 500)], STATUS, SIGNAL, thali_g=410)
    r = {x["photo_id"]: x for x in rows}
    assert r["p1"]["leftover_g"] == 190 and r["p1"]["total_area"] == pytest.approx(0.15) and r["p1"]["level_sum"] == 3
    assert r["p2"]["total_area"] == 0 and r["p2"]["level_sum"] == 0
    assert r["p3"]["leftover_g"] == 50 and r["p3"]["level_sum"] == ""
    assert len(problems) == 2


def test_agreement_and_report_label():
    rows = [{"leftover_g": g, "total_area": a, "level_sum": l, "scale_ref": "thali"}
            for g, a, l in [(0, 0, 0), (5, 0.01, 0), (50, 0.05, 1), (120, 0.08, 2), (200, 0.2, 3), (300, 0.15, 3)]]
    res = agreement(rows)
    assert res["n"] == 6 and res["spearman_area_vs_g"] == pytest.approx(1 - 6 * 2 / (6 * 35))
    assert res["clean_plate_table"] == {"both_clean": 1, "scale_clean_vision_not": 1,
                                        "vision_clean_scale_not": 0, "both_not_clean": 4}
    lo, hi = res["spearman_ci95"]
    assert lo <= res["spearman_area_vs_g"] <= hi
    md = report_md({"all": res}, [], synthetic=True)
    assert "SYNTHETIC" in md and "Fewer than 20" in md
