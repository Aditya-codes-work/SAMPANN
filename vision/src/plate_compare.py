"""Our plate reading vs Gemini's on the same photo, in plate_signal.csv columns.

read_ours()  one photo -> (status, rows, overlay png bytes) with the trained YOLO if a .pt is
             given and loads, else the colour heuristic (model_version heuristic_colour_v0)
compare()    per-class table of both readings plus agreement numbers

Agreement is not accuracy: neither side is ground truth. Weighed plates (audit_check.py) are.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from common import load_classes
from leftover_signal import DEFAULT_REFERENCE, load_reference, make_segmenter, photo_rows
from measure_pairs import measure_image

_SEGMENTERS: dict = {}


def get_segmenter(weights: Path | None, conf: float = 0.25):
    key = (str(weights) if weights else None, conf)
    if key not in _SEGMENTERS:
        _SEGMENTERS[key] = make_segmenter(weights, conf=conf) if weights else make_segmenter(None)
    return _SEGMENTERS[key]


def read_ours(image: bytes, suffix: str, date: str, meal: str, photo_id: str,
              weights: Path | None = None, conf: float = 0.25) -> tuple[dict, list[dict], bytes | None]:
    seg, model_version = get_segmenter(weights, conf)
    cfg = load_classes()
    names = set(seg.names.values())
    food = names & set(cfg["emitted_classes"])
    scale = cfg.get("scale_reference_class")
    scale = scale if scale in names else None
    ref = load_reference(DEFAULT_REFERENCE) if DEFAULT_REFERENCE.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        p = tmp / f"{photo_id}{suffix}"
        p.write_bytes(image)
        try:
            dets, shape = seg(str(p), tmp / "overlay")
            m = measure_image(dets, food, scale, shape)
        except Exception:
            m = None
        status, rows = photo_rows({"date": date, "meal": meal}, photo_id, m, ref, model_version)
        ov = next(iter(sorted((tmp / "overlay").glob("*"))), None) if (tmp / "overlay").exists() else None
        overlay = ov.read_bytes() if ov else None
    return status, rows, overlay


def compare(ours: list[dict], gemini: list[dict], classes: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Rows of one photo from each side -> (per-class table, summary).

    share_diff is |our leftover_share - Gemini's| per class (0 when both lack the class).
    share_mae is its mean over the classes either side found; class_jaccard is
    |classes both found| / |classes either found|.
    """
    classes = classes or load_classes()["emitted_classes"]
    o = {r["cls"]: r for r in ours}
    g = {r["cls"]: r for r in gemini}
    union = [c for c in classes if c in o or c in g]
    table = []
    for c in union:
        os_, gs = float(o[c]["leftover_share"]) if c in o else 0.0, float(g[c]["leftover_share"]) if c in g else 0.0
        table.append({
            "class": c,
            "ours_share": round(os_, 3) if c in o else None,
            "gemini_share": round(gs, 3) if c in g else None,
            "share_diff": round(abs(os_ - gs), 3),
            "ours_area_frac": round(float(o[c]["area_frac"]), 3) if c in o else None,
            "gemini_area_frac": round(float(g[c]["area_frac"]), 3) if c in g else None,
            "ours_level": o[c]["leftover_level"] if c in o and o[c]["leftover_level"] != "" else None,
            "gemini_level": g[c]["leftover_level"] if c in g else None,
        })
    df = pd.DataFrame(table, columns=["class", "ours_share", "gemini_share", "share_diff", "ours_area_frac",
                                      "gemini_area_frac", "ours_level", "gemini_level"])
    both = set(o) & set(g)
    summary = {
        "classes_ours": len(o),
        "classes_gemini": len(g),
        "class_jaccard": round(len(both) / len(union), 3) if union else 1.0,
        "share_mae": round(float(df["share_diff"].mean()), 3) if len(df) else 0.0,
        "top_class_agrees": (max(o, key=lambda c: float(o[c]["leftover_share"])) ==
                             max(g, key=lambda c: float(g[c]["leftover_share"]))) if o and g else (not o and not g),
    }
    return df, summary
