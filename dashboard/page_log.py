"""04 Log today: the day's register per hostel. Saving it updates next week's plan."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import streamlit as st

from . import hostels, theme
from .common import DEMO_WORLD, clear_world_cache, load_world, setup_message, world_dir, world_ready
from .page_menu import menu_card

FILES = ["meals.csv", "production.csv", "hall_meals.csv"]


def _backup() -> None:
    b = world_dir() / ".before_logging"
    if not b.exists():
        b.mkdir()
        for f in FILES:
            if (world_dir() / f).exists():
                shutil.copy2(world_dir() / f, b / f)


def _restore() -> bool:
    b = world_dir() / ".before_logging"
    if not b.exists():
        return False
    for f in FILES:
        if (b / f).exists():
            shutil.copy2(b / f, world_dir() / f)
    shutil.rmtree(b)
    return True


def _halls(d) -> list[str]:
    h = d.get("halls")
    keys = sorted(h["hall"].unique()) if h is not None and len(h) else []
    return sorted(keys, key=hostels.label)


def _planned(day: str, meal: str):
    """Dishes planned for this meal: from the menu on screen if it covers the day, else plan that day."""
    import menu_engine
    res = st.session_state.get("mn")
    if res is not None:
        m = res["menu"]
        g = m[(m["date"] == day) & (m["meal"] == meal)]
        if len(g):
            return g
    m, _ = menu_engine.plan(DEMO_WORLD, day, 1, d=load_world(), write=False)
    return m[m["meal"] == meal]


def show() -> None:
    theme.page_title("Log today", "Enter the day's register for each hostel. Saving it re-plans the coming week.")
    if not world_ready():
        setup_message("Logging", "cd brain\npython run_v3.py --quick")
        return
    d = load_world()
    halls = _halls(d)
    last = pd.Timestamp(d["meals"]["date"].max())
    c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="bottom")
    day = c1.date_input("Date", (last + pd.Timedelta(days=1)).date(), key="lg_day").strftime("%Y-%m-%d")
    meal = c2.selectbox("Meal", theme.MEALS, index=1, key="lg_meal", format_func=theme.MEAL_LABEL.get)
    c3.caption(f"Records so far run to {last:%A %d %B}.")

    key = f"lg_form_{day}_{meal}"
    if key not in st.session_state:
        st.session_state[key] = _blank(d, day, meal, halls)
    if st.button("Fill with example readings", help="Fills realistic readings for this meal, so you only need to "
                                                    "correct them."):
        st.session_state[key] = _from_counter(d, day, meal, halls)
        st.rerun()
    form = st.session_state[key]

    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.markdown("**Hostels**")
        hall_df = st.data_editor(form["halls"], hide_index=True, key=f"{key}_h", width="stretch", height=35 * 14 + 3,
                                 disabled=["Hostel"],
                                 column_config={"Diners": st.column_config.NumberColumn(min_value=0, step=1),
                                                "Bin (kg)": st.column_config.NumberColumn(min_value=0.0, format="%.1f")})
    with right:
        st.markdown("**Dishes, all hostels**")
        dishes = sorted(d["production"]["dish"].dropna().unique())
        dish_df = st.data_editor(form["dishes"], hide_index=True, num_rows="dynamic", key=f"{key}_d",
                                 width="stretch",
                                 column_config={"Dish": st.column_config.SelectboxColumn(options=dishes, required=True),
                                                "Cooked (kg)": st.column_config.NumberColumn(min_value=0.0, format="%.1f"),
                                                "Left in pots (kg)": st.column_config.NumberColumn(min_value=0.0,
                                                                                                   format="%.1f")})
    tot_head = int(pd.to_numeric(hall_df["Diners"], errors="coerce").fillna(0).sum())
    tot_bin = float(pd.to_numeric(hall_df["Bin (kg)"], errors="coerce").fillna(0).sum())
    c = st.columns(3)
    theme.kpi(c[0], "Diners", f"{tot_head:,}", "all hostels")
    theme.kpi(c[1], "Plate waste", f"{tot_bin:,.1f} kg", f"{1000 * tot_bin / tot_head:.0f} g per diner" if tot_head else "")
    lo = pd.to_numeric(dish_df["Left in pots (kg)"], errors="coerce").fillna(0).sum()
    theme.kpi(c[2], "Left in pots", f"{lo:,.1f} kg", "all dishes")
    st.write("")

    if st.button("Save and re-plan the next 7 days", type="primary"):
        problems = _check(hall_df, dish_df)
        if problems:
            for p in problems:
                st.error(p)
            return
        before = _planned_week(day)
        _save(d, day, meal, halls, hall_df, dish_df)
        st.session_state.pop(key, None)
        clear_world_cache()
        _replan(day, before)

    with st.expander("Rehearsal tools"):
        st.caption("Undo every entry saved from this page, to run the demo again from the start.")
        if st.button("Undo all logged entries"):
            if _restore():
                clear_world_cache()
                st.success("Restored the records to how they were before logging.")
            else:
                st.info("Nothing has been logged from this page yet.")


def _blank(d, day, meal, halls):
    g = _planned(day, meal)
    return {"halls": pd.DataFrame({"Hostel": [hostels.label(h) for h in halls], "Diners": [0] * len(halls),
                                   "Bin (kg)": [0.0] * len(halls)}),
            "dishes": pd.DataFrame({"Dish": g["dish"].tolist(), "Cooked (kg)": [0.0] * len(g),
                                    "Left in pots (kg)": [0.0] * len(g)})}


def _from_counter(d, day, meal, halls):
    from menu_sim import realize
    from synth_generate import Simulator
    g = _planned(day, meal)
    sim = Simulator.from_folder(str(world_dir()))
    mr, pr = realize(sim, g[["date", "meal", "dish"]].assign(date=day), np.random.default_rng())
    head, bin_kg = float(mr[0]["headcount"]), float(mr[0]["bin_kg"])
    h = d["halls"]
    recent = h[h["date"] < day].tail(28 * 3 * len(halls))
    share = recent.groupby("hall")["headcount"].sum()
    share = share / share.sum()
    rng = np.random.default_rng()
    noise = rng.normal(1, .04, len(halls))
    heads = np.array([share.get(x, 0) for x in halls]) * head * noise
    bins = np.array([share.get(x, 0) for x in halls]) * bin_kg * rng.normal(1, .12, len(halls))
    return {"halls": pd.DataFrame({"Hostel": [hostels.label(x) for x in halls], "Diners": heads.round().astype(int),
                                   "Bin (kg)": bins.clip(0).round(1)}),
            "dishes": pd.DataFrame({"Dish": [r["dish"] for r in pr],
                                    "Cooked (kg)": [round(float(r["cooked_kg"]), 1) for r in pr],
                                    "Left in pots (kg)": [round(float(r["leftover_kg"]), 1) for r in pr]})}


def _check(hall_df, dish_df) -> list[str]:
    out = []
    if pd.to_numeric(hall_df["Diners"], errors="coerce").fillna(0).sum() <= 0:
        out.append("Enter the number of diners for at least one hostel.")
    dd = dish_df.dropna(subset=["Dish"])
    if dd.empty:
        out.append("Add at least one dish.")
    cooked = pd.to_numeric(dd["Cooked (kg)"], errors="coerce").fillna(0)
    left = pd.to_numeric(dd["Left in pots (kg)"], errors="coerce").fillna(0)
    if (left > cooked).any():
        out.append("A dish has more left in the pots than was cooked: " + ", ".join(dd[left > cooked]["Dish"]))
    if dd["Dish"].duplicated().any():
        out.append("A dish is listed twice: " + ", ".join(dd[dd["Dish"].duplicated()]["Dish"]))
    return out


def _save(d, day, meal, halls, hall_df, dish_df) -> None:
    import menu_engine
    _backup()
    cal = d["calendar"]
    row = cal[cal["date"] == day]
    term = row["term"].iloc[0] if len(row) else "term"
    special = row["special_day"].iloc[0] if len(row) and pd.notna(row["special_day"].iloc[0]) else ""
    heads = pd.to_numeric(hall_df["Diners"], errors="coerce").fillna(0).astype(int).tolist()
    bins = pd.to_numeric(hall_df["Bin (kg)"], errors="coerce").fillna(0.0).tolist()
    dd = dish_df.dropna(subset=["Dish"])
    left = pd.to_numeric(dd["Left in pots (kg)"], errors="coerce").fillna(0.0)
    meals_rows = [{"date": day, "meal": meal, "headcount": int(sum(heads)), "bin_kg": round(sum(bins), 1),
                   "special_day": special, "term": term, "is_synthetic": True}]
    prod_rows = [{"date": day, "meal": meal, "dish": r["Dish"], "cooked_kg": round(float(r["Cooked (kg)"] or 0), 1),
                  "leftover_kg": round(float(r["Left in pots (kg)"] or 0), 1), "leftover_group": "", "note": "logged",
                  "is_synthetic": True} for _, r in dd.iterrows()]
    menu_engine.log_day(DEMO_WORLD, meals_rows, prod_rows)
    # hostel rows: diners and bin as entered, pot leftover split by diners
    tot = max(sum(heads), 1)
    hall_rows = pd.DataFrame({"date": day, "meal": meal, "hall": halls, "headcount": heads,
                              "plate_waste_kg": [round(b, 2) for b in bins],
                              "leftover_kg": [round(float(left.sum()) * h / tot, 2) for h in heads],
                              "segment": "logged", "is_synthetic": True})
    path = world_dir() / "hall_meals.csv"
    old = pd.read_csv(path)
    old = old[~((old["date"] == day) & (old["meal"] == meal))]
    pd.concat([old, hall_rows], ignore_index=True).sort_values(["date", "meal", "hall"]).to_csv(path, index=False)


def _planned_week(day: str):
    res = st.session_state.get("mn")
    return res["menu"] if res else None


def _replan(day: str, before) -> None:
    import menu_engine
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    with st.spinner("Learning from today and re-planning..."):
        new, _ = menu_engine.plan(DEMO_WORLD, nxt, 7, d=load_world(), write=False)
    changed = 0
    if before is not None:
        old = set(map(tuple, before[before["date"] >= nxt][["date", "meal", "dish"]].values))
        cur = set(map(tuple, new[["date", "meal", "dish"]].values))
        changed = len(cur - old) if old else 0
    st.session_state["mn"] = {"menu": new, "reps": [], "mode": "Week"}
    st.success(f"Saved. The next 7 days were re-planned from today's records"
               + (f": {changed} dish(es) changed." if before is not None else "."))
    st.markdown(menu_card(new), unsafe_allow_html=True)
