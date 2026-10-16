"""Load the config and input CSVs, and check their columns."""
from pathlib import Path

import pandas as pd
import yaml

REGISTER_COLS = ["date", "meal", "record_type", "items", "kg", "is_synthetic"]
PAIRS_COLS = ["pair_id", "date", "meal", "status", "scale_ref", "model_version", "is_synthetic"]
PLATES_COLS = ["pair_id", "date", "meal", "visual_class", "area_before", "area_after",
               "leftover_fraction", "confidence", "qc_flag", "is_synthetic"]
MENU_COLS = ["day", "meal", "item", "alternatives", "visual_class"]
MEALS = {"breakfast", "lunch", "dinner"}

ROOT = Path(__file__).resolve().parent
SHARED_CLASSES = ROOT.parent / "classes.yaml"


class InputError(ValueError):
    pass



def load_config(path=None, shared_classes=SHARED_CLASSES):
    """Load config.yaml. Fails if its class list doesn't match ../classes.yaml."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    check_classes(cfg, shared_classes)
    return cfg


def check_classes(cfg, shared_classes=SHARED_CLASSES):
    emitted = list(cfg["emitted_classes"])
    bad = sorted(set(cfg["menu_class_to_emitted"].values()) - set(emitted))
    if bad:
        raise InputError(f"config.yaml: menu_class_to_emitted targets not in emitted_classes: {bad}")
    shared_classes = Path(shared_classes)
    if shared_classes.exists():
        with open(shared_classes) as f:
            shared = yaml.safe_load(f).get("emitted_classes") or []
        if sorted(shared) != sorted(emitted):
            raise InputError(f"config.yaml emitted_classes {emitted} differ from {shared_classes} {shared}")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def to_bool(series):
    def one(v):
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in {"true", "1", "yes", "t"}:
            return True
        if s in {"false", "0", "no", "f"}:
            return False
        raise InputError(f"is_synthetic must be true/false, got {v!r}")
    return series.map(one)


def _check(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise InputError(f"{name}: missing columns {missing}")


def _normalise_keys(df, name):
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["meal"] = df["meal"].astype(str).str.strip().str.lower()
    bad = set(df["meal"]) - MEALS
    if bad:
        raise InputError(f"{name}: unknown meal values {sorted(bad)}")
    return df


def load_register(path):
    df = pd.read_csv(path)
    _check(df, REGISTER_COLS, "register")
    df = _normalise_keys(df, "register")
    df["record_type"] = df["record_type"].str.strip().str.lower()
    df["items"] = df["items"].fillna("")
    df["kg"] = pd.to_numeric(df["kg"], errors="raise")
    df["is_synthetic"] = to_bool(df["is_synthetic"])
    dup = df[df.record_type == "plate_waste"].duplicated(["date", "meal"])
    if dup.any():
        raise InputError("register: more than one plate_waste row for a meal")
    return df


def load_pairs(path):
    df = pd.read_csv(path)
    _check(df, PAIRS_COLS, "pairs_processed")
    df = _normalise_keys(df, "pairs_processed")
    df["pair_id"] = df["pair_id"].astype(str)
    df["status"] = df["status"].str.strip().str.lower()
    df["is_synthetic"] = to_bool(df["is_synthetic"])
    if df["pair_id"].duplicated().any():
        raise InputError("pairs_processed: duplicate pair_id")
    return df


def load_plates(path, emitted_classes):
    df = pd.read_csv(path)
    _check(df, PLATES_COLS, "plate_measurements")
    df = _normalise_keys(df, "plate_measurements")
    df["pair_id"] = df["pair_id"].astype(str)
    for c in ["area_before", "area_after"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
        if (df[c] < 0).any():
            raise InputError(f"plate_measurements: negative {c}")
    df["qc_flag"] = df["qc_flag"].fillna("ok").str.strip().str.lower()
    df["is_synthetic"] = to_bool(df["is_synthetic"])
    unknown = set(df["visual_class"]) - set(emitted_classes)
    if unknown:
        raise InputError(f"plate_measurements: classes not in config emitted_classes: {sorted(unknown)}")
    return df


def load_menu(path):
    df = pd.read_csv(path)
    _check(df, MENU_COLS, "menu")
    df["meal"] = df["meal"].str.strip().str.lower()
    return df
