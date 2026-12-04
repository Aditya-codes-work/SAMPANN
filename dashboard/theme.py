"""Colours, fonts and the small stylesheet shared by every page."""
from __future__ import annotations

import streamlit as st

GREEN = "#2F6B4F"        # leaf green, primary
GREEN_DARK = "#1F4A36"
GREEN_SOFT = "#E3EDE6"
TURMERIC = "#D99A1E"     # accent
CHILLI = "#B5452F"       # alerts / high waste
INK = "#1F2A24"
MUTED = "#6B746E"
LINE = "#E2DED3"
PAPER = "#FAF8F3"
CARD = "#FFFFFF"

# one colour per food class, used by charts and the thali drawing
FOOD = {"rice": "#E9E2CF", "flatbread": "#D8A86A", "dal_legume": "#E3B23C",
        "sabzi": "#6E9B45", "curd": "#F4F1EA", "other": "#B07A5A"}
FOOD_EDGE = {"rice": "#BFB59A", "flatbread": "#A8783E", "dal_legume": "#B8871B",
             "sabzi": "#4C7230", "curd": "#C9C3B5", "other": "#8A5A3E"}
FOOD_LABEL = {"rice": "Rice", "flatbread": "Roti", "dal_legume": "Dal", "sabzi": "Sabzi",
              "curd": "Curd", "other": "Other"}
MEALS = ["breakfast", "lunch", "dinner"]
MEAL_LABEL = {"breakfast": "Breakfast", "lunch": "Lunch", "dinner": "Dinner"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif !important;
}}
#MainMenu, footer, header [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
h2 {{ font-weight: 650; font-size: 1.55rem; margin-bottom: .2rem; }}
h3 {{ font-weight: 600; font-size: 1.1rem; }}

.sp-bar {{ display:flex; align-items:center; justify-content:space-between;
  border-bottom: 1px solid {LINE}; padding-bottom: .7rem; margin-bottom: 1.4rem; }}
.sp-mark {{ font-weight: 750; font-size: 1.35rem; letter-spacing: .14em; color: {GREEN_DARK}; }}
.sp-mark span {{ color: {TURMERIC}; }}
.sp-sub {{ color: {MUTED}; font-size: .86rem; margin-top: .1rem; }}
.sp-lead {{ color: {MUTED}; font-size: .95rem; margin: -.1rem 0 1.2rem 0; }}

.sp-card {{ background:{CARD}; border:1px solid {LINE}; border-radius: 14px; padding: 1.1rem 1.2rem; }}
.sp-kpi {{ background:{CARD}; border:1px solid {LINE}; border-radius: 12px; padding: .85rem 1rem; }}
.sp-kpi .k {{ color:{MUTED}; font-size:.78rem; text-transform: uppercase; letter-spacing:.06em; }}
.sp-kpi .v {{ color:{INK}; font-size:1.6rem; font-weight:650; margin-top:.15rem; }}
.sp-kpi .d {{ color:{MUTED}; font-size:.8rem; }}

.sp-tile {{ background:{CARD}; border:1px solid {LINE}; border-radius: 16px; padding: 1.3rem 1.3rem 1rem;
  height: 168px; }}
.sp-tile .n {{ color:{TURMERIC}; font-weight:700; font-size:.8rem; letter-spacing:.12em; }}
.sp-tile .t {{ color:{INK}; font-weight:650; font-size:1.15rem; margin:.35rem 0 .3rem; }}
.sp-tile .s {{ color:{MUTED}; font-size:.88rem; line-height:1.4; }}

/* buttons */
.stButton > button, .stDownloadButton > button {{ border-radius: 10px; border:1px solid {LINE};
  font-weight:550; padding: .45rem 1rem; }}
.stButton > button[kind="primary"] {{ background:{GREEN}; border-color:{GREEN}; }}
.stButton > button[kind="primary"]:hover {{ background:{GREEN_DARK}; border-color:{GREEN_DARK}; }}
/* nav: tertiary buttons in the header */
div[data-testid="stHorizontalBlock"] .sp-nav .stButton > button {{ border:none; background:transparent; }}

/* menu grid */
table.sp-menu {{ width:100%; border-collapse: separate; border-spacing:0; background:{CARD};
  border:1px solid {LINE}; border-radius:14px; overflow:hidden; font-size:.9rem; }}
table.sp-menu th {{ background:{GREEN}; color:#fff; font-weight:600; text-align:left; padding:.65rem .8rem; }}
table.sp-menu td {{ border-top:1px solid {LINE}; padding:.6rem .8rem; vertical-align:top; color:{INK}; }}
table.sp-menu td.day {{ font-weight:600; white-space:nowrap; width: 9.5rem; background:#FCFBF7; }}
table.sp-menu td.day small {{ display:block; color:{MUTED}; font-weight:400; }}
table.sp-menu .dish {{ display:block; line-height:1.45; }}
table.sp-menu .staple {{ color:{MUTED}; font-size:.8rem; }}
table.sp-menu tr.draft td {{ color:{MUTED}; }}
table.sp-menu .chg {{ background:#FBF0D6; border-radius:4px; padding:0 .2rem; }}

[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius: 10px; }}
[data-testid="stExpander"] {{ border:1px solid {LINE}; border-radius: 12px; background:{CARD}; }}
[data-testid="stMetric"] {{ background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:.7rem .9rem; }}
</style>
"""


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi(col, label: str, value: str, note: str = "") -> None:
    col.markdown(f'<div class="sp-kpi"><div class="k">{label}</div><div class="v">{value}</div>'
                 f'<div class="d">{note}</div></div>', unsafe_allow_html=True)


def page_title(title: str, lead: str = "") -> None:
    st.markdown(f"## {title}")
    if lead:
        st.markdown(f'<div class="sp-lead">{lead}</div>', unsafe_allow_html=True)
