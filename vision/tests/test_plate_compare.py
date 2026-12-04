import io

import numpy as np
import pytest
from PIL import Image

from plate_compare import compare, read_ours


def _row(c, share, area=0.1, level=""):
    return {"cls": c, "leftover_share": share, "area_frac": area, "leftover_level": level}


def test_compare_numbers():
    ours = [_row("rice", 0.7), _row("dal_legume", 0.3)]
    gem = [_row("rice", 0.5, level=2), _row("sabzi", 0.5, level=1)]
    df, s = compare(ours, gem)
    assert list(df["class"]) == ["rice", "dal_legume", "sabzi"]
    assert s["class_jaccard"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["share_mae"] == pytest.approx((0.2 + 0.3 + 0.5) / 3, abs=1e-3)
    assert s["top_class_agrees"] is True


def test_compare_empty_plates_agree():
    df, s = compare([], [])
    assert df.empty and s["class_jaccard"] == 1.0 and s["top_class_agrees"] is True


def test_read_ours_without_weights():
    a = np.full((200, 200, 3), (200, 200, 205), dtype=np.uint8)
    a[30:130, 30:130] = (225, 165, 30)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    status, rows, overlay = read_ours(buf.getvalue(), ".png", "2026-11-27", "lunch", "p1")
    assert status["status"] == "ok" and status["model_version"] == "heuristic_colour_v0"
    assert [r["cls"] for r in rows] == ["dal_legume"] and rows[0]["leftover_share"] == 1.0
    assert overlay is not None
