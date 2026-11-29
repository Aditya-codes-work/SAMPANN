"""Colour heuristic used when there are no trained weights in vision/weights/.

This is NOT a trained model. It labels pixels by colour so the photo -> plate_signal.csv
path can run end to end on a laptop with no .pt file and no torch. Its numbers only show
that the pipeline works; never report them as a measurement.

It has the same call shape as measure_pairs.YoloSegmenter, so leftover_signal.py and the
app can swap one for the other:

    seg = HeuristicSegmenter()
    dets, shape = seg("photo.jpg")          # list[Detection], (H, W)

Rules (HSV, hue in degrees, sat/val 0-1), applied to pixels that are not plate or background:
    dal_legume  yellow/orange  hue 25-55, sat >= 0.55
    flatbread   light brown    hue 15-45, sat 0.20-0.55, val >= 0.45
    sabzi       green          hue 55-170, sat >= 0.25
                red/brown      hue 0-25 or >= 330, sat >= 0.45, val 0.20-0.85
    rice        white, grainy  sat < 0.15, val >= 0.70, and local texture (a smooth white
                               plate has none, a heap of grains has a lot)
Curd and "other" are never emitted: white curd and a white or steel plate look the same by
colour alone. No thali class either, so scale_ref is always "image".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from measure_pairs import Detection

MODEL_VERSION = "heuristic_colour_v0"
HEURISTIC_CONF = 0.30          # fixed and low on purpose: this is a guess, not a model
MAX_SIDE = 512
MIN_CLASS_FRAC = 0.005         # classes covering less than 0.5% of the photo are dropped
RICE_TEXTURE = 0.035          # local std of brightness: grains have it, a smooth plate does not


def _hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rgb.astype(float) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = (60 * ((g[rm] - b[rm]) / d[rm])) % 360
    h[gm] = 60 * ((b[gm] - r[gm]) / d[gm]) + 120
    h[bm] = 60 * ((r[bm] - g[bm]) / d[bm]) + 240
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over a k x k window (k odd), same size as a, edges padded."""
    p = k // 2
    a = np.pad(a.astype(float), p, mode="edge")
    c = a.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def _smooth(mask: np.ndarray, k: int = 5) -> np.ndarray:
    # majority vote in a k x k window: removes speckle and fills pinholes
    return _box_mean(mask, k) > 0.5


def classify(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """rgb HxWx3 uint8 -> {class: bool mask}. Masks do not overlap."""
    h, s, v = _hsv(rgb)
    texture = np.sqrt(np.maximum(_box_mean(v ** 2, 5) - _box_mean(v, 5) ** 2, 0))

    dal = (h >= 25) & (h < 55) & (s >= 0.55) & (v >= 0.35)
    bread = (h >= 15) & (h < 45) & (s >= 0.20) & (s < 0.55) & (v >= 0.45)
    green = (h >= 55) & (h < 170) & (s >= 0.25) & (v >= 0.15)
    red = ((h < 25) | (h >= 330)) & (s >= 0.45) & (v >= 0.20) & (v <= 0.85)
    rice = (s < 0.15) & (v >= 0.70) & (texture >= RICE_TEXTURE)

    out: dict[str, np.ndarray] = {}
    taken = np.zeros(h.shape, dtype=bool)
    # order matters only where rules overlap (dal before bread)
    for cls, m in [("dal_legume", dal), ("sabzi", green | red), ("flatbread", bread), ("rice", rice)]:
        m = _smooth(m) & ~taken
        if m.mean() >= MIN_CLASS_FRAC:
            out[cls] = m
            taken |= m
    return out


class HeuristicSegmenter:
    names = {0: "rice", 1: "flatbread", 2: "dal_legume", 3: "sabzi"}

    def __call__(self, image: str, overlay_dir: Path | None = None) -> tuple[list[Detection], tuple[int, int]]:
        img = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        rgb = np.asarray(img)
        masks = classify(rgb)
        dets = [Detection(c, HEURISTIC_CONF, m) for c, m in masks.items()]
        if overlay_dir is not None:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            overlay(rgb, masks).save(overlay_dir / (Path(image).stem + ".png"))
        return dets, rgb.shape[:2]


COLOURS = {"rice": (80, 160, 255), "flatbread": (255, 140, 0), "dal_legume": (255, 230, 0),
           "sabzi": (0, 200, 80), "curd": (200, 0, 200), "other": (128, 128, 128)}


def overlay(rgb: np.ndarray, masks: dict[str, np.ndarray], alpha: float = 0.5) -> Image.Image:
    out = rgb.astype(float).copy()
    for c, m in masks.items():
        out[m] = (1 - alpha) * out[m] + alpha * np.array(COLOURS.get(c, (255, 0, 0)), dtype=float)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))
