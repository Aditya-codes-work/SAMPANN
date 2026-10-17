import numpy as np
import pytest

from measure_pairs import Detection
from select_for_labelling import pick, read_exclude_list, score_photo


def box(x0, x1):
    m = np.zeros((10, 10), bool)
    m[:, x0:x1] = True
    return m


def test_score():
    assert score_photo([]) == {"uncertainty": 1.0, "n_masks": 0, "mixed_overlap": 0.0}
    s = score_photo([Detection("sabzi", .8, box(0, 6)), Detection("dal_legume", .4, box(4, 10))])
    assert s["uncertainty"] == pytest.approx(0.4) and s["mixed_overlap"] == pytest.approx(0.2)
    s = score_photo([Detection("rice", .8, box(0, 6)), Detection("rice", .8, box(4, 10))])
    assert s["mixed_overlap"] == 0.0   # same class overlapping is not confusion


def rows():
    return [
        {"photo": "a", "date": "d1", "meal": "lunch", "uncertainty": 0.2, "n_masks": 3, "mixed_overlap": 0},
        {"photo": "b", "date": "d1", "meal": "lunch", "uncertainty": 0.6, "n_masks": 2, "mixed_overlap": 0},
        {"photo": "c", "date": "d1", "meal": "lunch", "uncertainty": 1.0, "n_masks": 0, "mixed_overlap": 0},
        {"photo": "d", "date": "d2", "meal": "dinner", "uncertainty": 0.5, "n_masks": 2, "mixed_overlap": 0.3},
    ]


def test_pick_order_empty_last_and_cap():
    assert [r["photo"] for r in pick(rows(), 4)] == ["b", "d", "a", "c"]
    assert [r["photo"] for r in pick(rows(), 1, include_empty=True)] == ["c"]
    assert [r["photo"] for r in pick(rows(), 3, max_per_meal=1)] == ["b", "d"]


def test_exclude_list(tmp_path):
    (tmp_path / "m.csv").write_text("file,source,date,meal,plate,side,split\nmess__2026-10-17_lunch_A1_after.jpg,mess,,,,,test\n")
    (tmp_path / "l.txt").write_text("x.jpg\ny.png\n")
    assert read_exclude_list(tmp_path / "m.csv") == {"2026-10-17_lunch_A1_after"}
    assert read_exclude_list(tmp_path / "l.txt") == {"x", "y"}
