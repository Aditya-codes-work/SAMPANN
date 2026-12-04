"""03 Menu making: next week's or month's menu as a menu card, with cooking quantities per hostel."""
from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from . import hostels, theme
from .common import BRAIN, DEMO_WORLD, csv, load_world, setup_message, world_ready


def _plan(mode, start, month, rules, locks, bans):
    import menu_engine
    d = load_world()
    cfg = menu_engine.load_config()
    if mode == "Week":
        menu, rep = menu_engine.plan(DEMO_WORLD, start, 7, d=d, locks=locks, bans=bans, overrides=rules, write=False)
        return menu, [rep]
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["menu_engine"].update(rules)
    return menu_engine.plan_month(DEMO_WORLD, month, d=d, cfg=cfg2, locks=locks, bans=bans)


def show() -> None:
    theme.page_title("Menu making", "The planner picks dishes students eat and waste least, within the mess rules, "
                                    "and works out how much to cook in every hostel.")
    if not world_ready():
        setup_message("Menu planning", "cd brain\npython run_v3.py --quick")
        return
    import menu_engine
    d = load_world()
    cfg = menu_engine.load_config()["menu_engine"]
    last = pd.Timestamp(d["meals"]["date"].max())
    nxt = last + pd.Timedelta(days=1)

    c1, c2, c3 = st.columns([1, 1.2, 2], vertical_alignment="bottom")
    mode = c1.segmented_control("Plan for", ["Week", "Month"], default="Week", key="mn_mode") or "Week"
    start, month = None, None
    if mode == "Week":
        start = c2.date_input("Starting", nxt.date(), min_value=nxt.date(), key="mn_start").strftime("%Y-%m-%d")
    else:
        months = [(nxt + pd.DateOffset(months=i)).strftime("%Y-%m") for i in range(0, 3)]
        if nxt.day > 20:
            months = months[1:] + [(nxt + pd.DateOffset(months=3)).strftime("%Y-%m")]
        month = c2.selectbox("Month", months, key="mn_month", format_func=lambda m: pd.Period(m).strftime("%B %Y"))

    dishes = sorted(d["production"]["dish"].dropna().unique())
    with st.expander("Rules"):
        r1, r2, r3 = st.columns(3)
        window = r1.number_input("Don't repeat a dish within (days)", 1, 14, int(cfg["repeat_window_days"]))
        consec = r1.checkbox("Never on two days in a row", bool(cfg["no_consecutive_days"]))
        dw = r2.slider("Favour popular dishes", 0.0, 1.0, float(cfg["demand_weight"]), 0.05,
                       help="0 = only minimise waste. Higher = also prefer dishes students eat more of.")
        protein = r2.checkbox("Protein at lunch and dinner", True)
        cap = r3.number_input("Weekly food budget, INR (0 = no limit)", 0, 10_000_000, 0, step=50_000)
        bans = st.multiselect("Never serve", dishes, key="mn_bans")
        st.caption("Fix a dish on a day: add a row.")
        locks_df = st.data_editor(
            pd.DataFrame({"date": pd.Series(dtype="object"), "meal": pd.Series(dtype="object"),
                          "dish": pd.Series(dtype="object")}),
            num_rows="dynamic", hide_index=True, key="mn_locks", width="stretch",
            column_config={"date": st.column_config.DateColumn("Date"),
                           "meal": st.column_config.SelectboxColumn("Meal", options=theme.MEALS),
                           "dish": st.column_config.SelectboxColumn("Dish", options=dishes)})
    locks = [(pd.Timestamp(r.date).strftime("%Y-%m-%d"), r.meal, r.dish) for r in locks_df.itertuples()
             if pd.notna(r.date) and r.meal and r.dish]
    rules = {"repeat_window_days": int(window), "demand_weight": float(dw), "no_consecutive_days": consec,
             "weekly_cost_cap_inr": float(cap) or None, "protein_meals": cfg["protein_meals"] if protein else []}

    if c3.button("Plan menu", type="primary"):
        with st.spinner("Scoring dishes and solving the menu..."):
            try:
                menu, reps = _plan(mode, start, month, rules, locks, bans)
                st.session_state["mn"] = {"menu": menu, "reps": reps, "mode": mode}
            except (Exception, SystemExit) as e:
                st.error(f"The planner couldn't finish: {e}")
    res = st.session_state.get("mn")
    if not res:
        return
    menu, reps = res["menu"], res["reps"]
    violations = sum(sum(r["violations"].values()) for r in reps)

    st.write("")
    c = st.columns(4)
    theme.kpi(c[0], "Days planned", f"{menu['date'].nunique()}",
              f"{pd.Timestamp(menu['date'].min()):%d %b} to {pd.Timestamp(menu['date'].max()):%d %b}")
    theme.kpi(c[1], "Mess rules met", "All" if violations == 0 else f"{violations} broken",
              "repeats, protein, no back-to-back")
    theme.kpi(c[2], "Expected waste", f"{menu['expected_waste_kg'].sum():,.0f} kg", "plate + pot, all hostels")
    ev = csv(BRAIN / "outputs" / "SYNTHETIC_v3_menu_eval" / "sim_by_seed.csv")
    if ev is not None and len(ev):
        theme.kpi(c[3], "Less waste than past menus", f"{ev['reduction_vs_historical_pct'].mean():.1f}%",
                  "8-week back-test")
    else:
        theme.kpi(c[3], "Diners per day", f"{menu.groupby('date')['headcount_p50'].first().mean():,.0f}", "forecast")

    st.write("")
    st.markdown("#### Menu")
    st.markdown(menu_card(menu), unsafe_allow_html=True)
    if "block" in menu.columns:
        st.caption("The first week is final. Later weeks are drafts that are re-planned every Sunday "
                   "from the week just served.")
    grid = menu.groupby(["date", "meal"])["dish"].apply(", ".join).unstack().reindex(columns=theme.MEALS)
    st.download_button("Download menu (CSV)", grid.to_csv(), "sampann_menu.csv", "text/csv")

    st.write("")
    quantities(menu)
    review(menu, d)


def dish_name(x: str) -> str:
    """Display name: drops register notes like '(name unclear)'."""
    import re
    return re.sub(r"\s*\((name unclear|unclear|misc)\)", "", str(x)).strip()


def menu_card(menu: pd.DataFrame) -> str:
    head = "".join(f"<th>{theme.MEAL_LABEL[m]}</th>" for m in theme.MEALS)
    rows = []
    for day, g in menu.groupby("date", sort=True):
        ts = pd.Timestamp(day)
        draft = "block" in g.columns and (g["block"] == "draft").all()
        cells = []
        for m in theme.MEALS:
            gm = g[g["meal"] == m]
            main = "".join(f'<span class="dish">{html.escape(dish_name(x))}</span>' for x in gm[~gm["staple"]]["dish"])
            st_ = ", ".join(html.escape(dish_name(x)) for x in gm[gm["staple"]]["dish"])
            cells.append(f"<td>{main}" + (f'<span class="staple">with {st_}</span>' if st_ else "") + "</td>")
        rows.append(f'<tr class="{"draft" if draft else ""}"><td class="day">{ts:%A}<small>{ts:%d %b}</small></td>'
                    + "".join(cells) + "</tr>")
    return f'<table class="sp-menu"><tr><th>Day</th>{head}</tr>{"".join(rows)}</table>'


def quantities(menu: pd.DataFrame) -> None:
    st.markdown("#### How much to cook")
    hall_cols = hostels.cook_columns(menu.columns)          # cook_kg_Hall_03 -> Hostel A
    if not hall_cols:
        st.info("No hostel split available for this plan.")
        return
    order = sorted(hall_cols, key=lambda c: hall_cols[c])
    days = sorted(menu["date"].unique())
    c1, c2, c3 = st.columns([1.3, 1, 1.4])
    day = c1.selectbox("Day", days, key="q_day", format_func=lambda x: pd.Timestamp(x).strftime("%A %d %b"))
    meal = c2.selectbox("Meal", theme.MEALS, index=1, key="q_meal", format_func=theme.MEAL_LABEL.get)
    choice = c3.selectbox("Hostel", ["All hostels"] + [hall_cols[c] for c in order], key="q_hall")
    g = menu[(menu["date"] == day) & (menu["meal"] == meal)].copy()
    if g.empty:
        st.info("Nothing planned for this meal.")
        return
    total_head = float(g["headcount_p50"].iloc[0])
    share = {c: float(g[c].sum() / g["cook_kg"].sum()) for c in order}

    if choice == "All hostels":
        heads = {c: round(total_head * share[c]) for c in order}
        t = g[["dish"] + order].rename(columns=hall_cols)
        t["dish"] = t["dish"].map(dish_name)
        t = t.set_index("dish")
        t["All hostels"] = t.sum(axis=1)
        t.index.name = "Dish (kg to cook)"
        st.dataframe(t.round(1), width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in t.columns})
        st.markdown("<span style='color:#6B746E;font-size:.85rem'>Diners expected: " + " · ".join(
            f"{hall_cols[c].replace('Hostel ', '')} {heads[c]:,}" for c in order) + "</span>", unsafe_allow_html=True)
        st.caption("Cooked kg per dish for each hostel, from tomorrow's diner forecast. Pick one hostel above "
                   "to enter its own headcount.")
        return

    col = next(c for c in order if hall_cols[c] == choice)
    forecast = int(round(total_head * share[col]))
    h1, h2 = st.columns([1, 2], vertical_alignment="bottom")
    entered = h1.number_input(f"{choice}: diners for {theme.MEAL_LABEL[meal].lower()}", 0, 20_000, forecast,
                              step=10, key=f"q_head_{col}_{day}_{meal}")
    h2.caption(f"Forecast: {forecast:,} diners. Change it to tonight's count and the quantities follow.")
    k = entered / forecast if forecast else 0.0
    t = pd.DataFrame({"Dish": g["dish"].map(dish_name), "Cook (kg)": (g[col] * k).round(1),
                      "Keep ready extra (kg)": ((g["served_p80_kg"] - g["served_p50_kg"]) * share[col] * k).round(1),
                      "Per diner (g)": (1000 * g[col] / max(forecast, 1)).round(0)})
    st.dataframe(t, hide_index=True, width="stretch")
    st.caption(f"Total {t['Cook (kg)'].sum():,.1f} kg for {entered:,} diners. 'Keep ready extra' covers a busier "
               "than usual meal (8 times in 10).")


def review(menu: pd.DataFrame, d: dict) -> None:
    import feedback
    with st.expander("Mess committee review"):
        st.caption("Untick any dish the committee wants off this menu. The planner remembers and avoids it next time.")
        rev = menu[~menu["staple"]][["date", "meal", "dish"]].assign(keep=True)
        rev["meal"] = rev["meal"].map(theme.MEAL_LABEL)
        edited = st.data_editor(rev, hide_index=True, key="mn_review", width="stretch",
                                disabled=["date", "meal", "dish"],
                                column_config={"keep": st.column_config.CheckboxColumn("Keep")})
        if st.button("Approve menu"):
            gone = edited[~edited["keep"]]
            rows = [{"month": r.date[:7], "date": r.date, "meal": r.meal.lower(), "old_dish": r.dish, "new_dish": "",
                     "action": "remove", "reason": "committee review"} for r in gone.itertuples()]
            if rows:
                feedback.add_menu_edits(d["data_dir"], d["synthetic"], rows)
            st.success("Menu approved." + (f" {len(rows)} dish(es) will be avoided next time." if rows else ""))
