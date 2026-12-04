"""Paths and cached data loaders shared by the pages."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
BRAIN = ROOT / "brain"
VISION = ROOT / "vision"
for p in (BRAIN, VISION / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEMO_WORLD = "data/synthetic/SYNTHETIC_v3_seed7"     # the dataset the menu and log pages run on
CAMPUS = BRAIN / "data" / "campus"
CAMPUS_OUT = BRAIN / "outputs" / "campus"


def world_dir() -> Path:
    return BRAIN / DEMO_WORLD


def world_ready() -> bool:
    return (world_dir() / "meals.csv").exists()


def stamp(folder: Path) -> float:
    return sum(p.stat().st_mtime for p in Path(folder).glob("*.csv"))


@st.cache_data(show_spinner=False)
def _load_world(stamp_value: float):
    import menu_engine
    return menu_engine.load(DEMO_WORLD)


def load_world():
    return _load_world(stamp(world_dir()))


def clear_world_cache() -> None:
    _load_world.clear()


@st.cache_data(show_spinner=False)
def read_csv(path: str, stamp_value: float = 0.0) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def csv(path: Path) -> pd.DataFrame | None:
    return read_csv(str(path), path.stat().st_mtime if path.exists() else 0.0)


def setup_message(what: str, command: str) -> None:
    st.markdown(f'<div class="sp-card"><b>{what} is not set up on this computer yet.</b><br>'
                f'<span style="color:#6B746E">Run this once from the SAMPANN folder, then refresh:</span>'
                f'<pre style="margin:.6rem 0 0">{command}</pre></div>', unsafe_allow_html=True)
