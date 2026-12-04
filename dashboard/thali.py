"""A drawn steel mess thali (SVG) filled to show what is left in each compartment.

Layout follows the plate used in the mess: one large compartment (rice), one rectangular
compartment (roti), three round bowls (dal, sabzi, curd). "Other" is shown as a tag.
"""
from __future__ import annotations

import math

from .theme import FOOD, FOOD_EDGE, FOOD_LABEL, MUTED

LEVEL_WORD = {0: "none", 1: "a little", 2: "about half", 3: "most"}

# compartment geometry in a 600 x 400 box
RECTS = {"flatbread": (22, 22, 318, 118), "rice": (22, 158, 318, 220)}
BOWLS = {"dal_legume": (478, 78), "sabzi": (478, 200), "curd": (478, 322)}
BOWL_R = 56


def fill_of(row: dict) -> float:
    """0..1 amount left: from leftover_level (0-3) when there is one, else from area_frac."""
    lv = row.get("leftover_level")
    if lv not in (None, "") and not (isinstance(lv, float) and math.isnan(lv)):
        return max(0.0, min(1.0, float(lv) / 3))
    try:
        return max(0.0, min(1.0, float(row.get("area_frac", 0)) / 0.15))
    except (TypeError, ValueError):
        return 0.0


def word_of(f: float) -> str:
    return LEVEL_WORD[0 if f < 0.08 else 1 if f < 0.4 else 2 if f < 0.75 else 3]


def svg(rows: list[dict], title: str = "", width: int = 360) -> str:
    amount = {r["cls"]: fill_of(r) for r in rows}
    parts = [f'<svg viewBox="0 0 600 430" width="{width}" xmlns="http://www.w3.org/2000/svg" '
             'font-family="Inter, Segoe UI, sans-serif">',
             '<defs><linearGradient id="steel" x1="0" y1="0" x2="1" y2="1">'
             '<stop offset="0" stop-color="#EEF0F1"/><stop offset=".55" stop-color="#C9CDD0"/>'
             '<stop offset="1" stop-color="#E4E7E9"/></linearGradient>'
             '<linearGradient id="well" x1="0" y1="0" x2="0" y2="1">'
             '<stop offset="0" stop-color="#B9BEC2"/><stop offset="1" stop-color="#DADDE0"/></linearGradient></defs>',
             '<rect x="4" y="4" width="592" height="392" rx="34" fill="url(#steel)" stroke="#A9AEB2" stroke-width="3"/>']

    def label(x, y, cls, f):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-size="19" font-weight="600" '
                     f'fill="#2B3530" paint-order="stroke" stroke="#F4F5F6" stroke-width="5">{FOOD_LABEL[cls]}</text>')
        parts.append(f'<text x="{x}" y="{y + 22}" text-anchor="middle" font-size="15" fill="#4E5752" '
                     f'paint-order="stroke" stroke="#F4F5F6" stroke-width="4">{word_of(f) if cls in amount else "none"}</text>')

    for cls, (x, y, w, h) in RECTS.items():
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="22" fill="url(#well)" '
                     'stroke="#9EA4A8" stroke-width="2"/>')
        f = amount.get(cls, 0.0)
        if f > 0:
            s = math.sqrt(f)
            fw, fh = (w - 16) * s, (h - 16) * s
            parts.append(f'<rect x="{x + (w - fw) / 2:.1f}" y="{y + (h - fh) / 2:.1f}" width="{fw:.1f}" '
                         f'height="{fh:.1f}" rx="{14 * s + 4:.1f}" fill="{FOOD[cls]}" stroke="{FOOD_EDGE[cls]}" '
                         'stroke-width="2" opacity=".95"/>')
        label(x + w / 2, y + h / 2 - 4, cls, f)

    for cls, (cx, cy) in BOWLS.items():
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{BOWL_R}" fill="url(#well)" stroke="#9EA4A8" stroke-width="2"/>')
        f = amount.get(cls, 0.0)
        if f > 0:
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{(BOWL_R - 7) * math.sqrt(f):.1f}" fill="{FOOD[cls]}" '
                         f'stroke="{FOOD_EDGE[cls]}" stroke-width="2" opacity=".95"/>')
        label(cx, cy - 2, cls, f)

    if "other" in amount:
        parts.append(f'<rect x="22" y="398" width="200" height="28" rx="14" fill="{FOOD["other"]}" opacity=".9"/>'
                     f'<text x="122" y="417" text-anchor="middle" font-size="15" fill="#fff">'
                     f'Other: {word_of(amount["other"])}</text>')
    if title:
        parts.append(f'<text x="578" y="420" text-anchor="end" font-size="15" fill="{MUTED}">{title}</text>')
    parts.append("</svg>")
    return "".join(parts)
