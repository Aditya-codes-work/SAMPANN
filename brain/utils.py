"""Small helpers used by every brain script: config, paths, kg parsing.

(Not called common.py because vision/src/common.py exists and the app imports both.)
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
CLASSES_FILE = ROOT.parent / "classes.yaml"
# outputs/, models/ and feedback/ go here. The tests point it at a temp folder.
OUT_ROOT = Path(os.environ.get("SAMPANN_BRAIN_OUT", ROOT))


class InputError(ValueError):
    pass


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if CLASSES_FILE.exists():
        with open(CLASSES_FILE) as f:
            classes = yaml.safe_load(f)["emitted_classes"]
        bad = sorted(set(cfg["category_to_vision"].values()) - set(classes))
        if bad:
            raise InputError(f"config.yaml category_to_vision uses classes not in classes.yaml: {bad}")
    return cfg


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def norm(name):
    return " ".join(str(name).strip().lower().split())


def run_name(data_dir, synthetic):
    # every output folder of a synthetic run has SYNTHETIC in its name
    name = Path(data_dir).name
    if synthetic and "SYNTHETIC" not in name.upper():
        name = "SYNTHETIC_" + name
    return name


def out_dir(data_dir, synthetic, kind="outputs"):
    d = OUT_ROOT / kind / run_name(data_dir, synthetic)
    d.mkdir(parents=True, exist_ok=True)
    return d


def banner(synthetic):
    if synthetic:
        return "**SYNTHETIC: generated data, only tests the code. Says nothing about the real mess.**\n\n"
    return ""


def parse_kg(value):
    """Turns register values like '3.1', '3.1 kg', '750 g', 'Nil', '' into kg (float or NaN)."""
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().lower()
    if s in {"", "nan", "none", "na", "n/a", "?"}:
        return np.nan
    if s in {"nil", "nill", "-", "--", "zero", "0"}:
        return 0.0
    s = s.replace(",", ".")
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*(kg|kgs|g|gm|gms|gram|grams)?\.?", s)
    if not m:
        raise InputError(f"can't read {value!r} as a weight")
    num = float(m.group(1))
    if m.group(2) in {"g", "gm", "gms", "gram", "grams"}:
        num = num / 1000
    return num


def to_bool(series):
    def one(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        s = str(v).strip().lower()
        if s in {"true", "1", "yes", "t", "y"}:
            return True
        if s in {"false", "0", "no", "f", "n", "", "nan"}:
            return False
        raise InputError(f"is_synthetic must be true/false, got {v!r}")
    return series.map(one)


def parse_dates(series, name):
    """ISO dates (2026-10-15) first, then day-first dates (15.10.26, 15/10/2026, 15-10-2026)."""
    out = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    for fmt in ["%d/%m/%y", "%d/%m/%Y"]:
        rest = out.isna() & series.notna()
        if not rest.any():
            break
        text = series[rest].astype(str).str.replace(".", "/", regex=False).str.replace("-", "/", regex=False)
        out[rest] = pd.to_datetime(text, format=fmt, errors="coerce")
    if out.isna().any():
        bad = series[out.isna()].astype(str).unique()[:5]
        raise InputError(f"{name}: can't read these dates: {list(bad)}")
    return out.dt.strftime("%Y-%m-%d")


def wape(actual, pred):
    actual = np.asarray(actual, float)
    pred = np.asarray(pred, float)
    total = np.abs(actual).sum()
    return float(np.abs(actual - pred).sum() / total) if total > 0 else np.nan


def pinball(actual, pred, q):
    diff = np.asarray(actual, float) - np.asarray(pred, float)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
