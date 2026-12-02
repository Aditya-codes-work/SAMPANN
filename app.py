# SAMPANN dashboard. Run from the repo root:  python -m streamlit run app.py
# Pages live in dashboard/: data & trends, plate scan, menu making, log today.
import streamlit as st

st.set_page_config(page_title="SAMPANN", page_icon="assets/sampann_icon.png", layout="wide",
                   initial_sidebar_state="collapsed")

from dashboard import theme  # noqa: E402
from dashboard import page_log, page_menu, page_plates, page_trends  # noqa: E402

PAGES = {
    "trends": ("01", "Data & trends", "Six months of campus waste, the 7-day forecast and how each hostel compares.",
               page_trends.show),
    "plates": ("02", "Plate scan", "After-meal plate photos read by our model, checked against an LLM.",
               page_plates.show),
    "menu": ("03", "Menu making", "Next week's or month's menu, with cooking quantities for every hostel.",
             page_menu.show),
    "log": ("04", "Log today", "Enter today's register. The next week's plan updates from it.", page_log.show),
}


def go(page: str) -> None:
    st.query_params["page"] = page
    st.session_state["page"] = page


def header(current: str) -> None:
    left, right = st.columns([3, 5], vertical_alignment="center")
    with left:
        st.markdown('<div class="sp-mark">SAMP<span>A</span>NN</div>'
                    '<div class="sp-sub">Smart mess planning for less food waste</div>', unsafe_allow_html=True)
    with right:
        cols = st.columns(len(PAGES) + 1)
        items = [("home", "Home")] + [(k, v[1]) for k, v in PAGES.items()]
        for col, (key, name) in zip(cols, items):
            col.button(name, key=f"nav_{key}", on_click=go, args=(key,), width="stretch",
                       type="primary" if key == current else "tertiary")
    st.markdown('<div class="sp-bar"></div>', unsafe_allow_html=True)


def home() -> None:
    st.markdown("## Plan the mess around what students actually eat")
    st.markdown('<div class="sp-lead">SAMPANN learns from the mess registers and plate photos, forecasts '
                'demand and waste, and plans menus and cooking quantities that waste less.</div>',
                unsafe_allow_html=True)
    cols = st.columns(4, gap="medium")
    for col, (key, (num, title, sub, _)) in zip(cols, PAGES.items()):
        with col:
            st.markdown(f'<div class="sp-tile"><div class="n">{num}</div><div class="t">{title}</div>'
                        f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)
            st.button("Open", key=f"open_{key}", on_click=go, args=(key,), width="stretch")
    st.write("")
    st.markdown("#### How the loop works")
    steps = [("Record", "Daily register: headcount, kg cooked, kg left in pots, bin kg, plate photos."),
             ("Learn", "Forecast models and per-dish waste scores update from the new day."),
             ("Plan", "The optimiser picks next week's dishes and quantities, within the mess rules."),
             ("Review", "Staff edit the draft; their changes feed back into the next plan.")]
    cols = st.columns(4, gap="medium")
    for i, (col, (t, s)) in enumerate(zip(cols, steps), 1):
        col.markdown(f'<div class="sp-card"><div style="color:{theme.TURMERIC};font-weight:700;'
                     f'font-size:.8rem;letter-spacing:.12em">STEP {i}</div><div style="font-weight:600;'
                     f'margin:.25rem 0">{t}</div><div style="color:{theme.MUTED};font-size:.88rem">{s}</div></div>',
                     unsafe_allow_html=True)


theme.apply()
page = st.session_state.get("page") or st.query_params.get("page", "home")
if page not in PAGES and page != "home":
    page = "home"
header(page)
if page == "home":
    home()
else:
    PAGES[page][3]()
