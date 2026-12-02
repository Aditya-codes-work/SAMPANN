"""Hostel display names. Data keeps its own keys; only what is shown changes."""
from __future__ import annotations

import re

# simulator keys -> letters. Hall_M is the 2,750-seat hostel and Hall_T the 1,250-seat one;
# the eleven 750-seat hostels take the remaining letters in order. Change letters here only.
SIM_TO_LETTER = {"Hall_M": "M", "Hall_T": "L", **{f"Hall_{i:02d}": chr(ord("A") + i - 3) for i in range(3, 14)}}

# real campus export hall names -> the same letters (Tejas is the 1,250-seat hostel)
REAL_TO_LETTER: dict[str, str] = {"Tejas Hall": "L"}


def label(key: str) -> str:
    letter = SIM_TO_LETTER.get(key) or REAL_TO_LETTER.get(key)
    return f"Hostel {letter}" if letter else key


def letters_for_real(names: list[str]) -> dict[str, str]:
    """Give every real hall a letter: fixed ones first, the rest A, B, C... in name order."""
    used = set(REAL_TO_LETTER.values()) | {"M"}
    free = [c for c in "ABCDEFGHIJKLM" if c not in used]
    out = {}
    for n in sorted(names):
        if n in REAL_TO_LETTER:
            out[n] = REAL_TO_LETTER[n]
    rest = [n for n in sorted(names) if n not in out]
    # the biggest real hostel (by leftover kg logged) is not known from names, so M stays free for
    # whichever name is left over last; fine for display
    for n, c in zip(rest, free + ["M"]):
        out[n] = c
    return {n: f"Hostel {c}" for n, c in out.items()}


def cook_columns(columns) -> dict[str, str]:
    """cook_kg_Hall_03 -> Hostel A, for the per-hostel quantity columns of a cook plan."""
    out = {}
    for c in columns:
        m = re.match(r"cook_kg_(.+)$", c)
        if m:
            out[c] = label(m.group(1))
    return out
