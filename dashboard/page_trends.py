"""01 Data & trends: six months of real campus waste, the 7-day forecast and hostel comparison."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from . import hostels, theme
from .common import CAMPUS, CAMPUS_OUT, csv, setup_message

TARGETS = {"plate_waste_kg": "Plate waste (bin)", "leftover_kg": "Cooked leftover (pots)"}
COLORS = alt.Scale(domain=list(TARGETS.values()), range=[theme.GREEN, theme.TURMERIC])


def _axis():
    return dict(labelColor=theme.MUTED, titleColor=theme.MUTED, gridColor="#EEEAE0", domainColor=theme.LINE,
                tickColor=theme.LINE, labelFont="Inter", titleFont="Inter")


def _chart(c, height=280):
    return (c.properties(height=height).configure_axis(**_axis()).configure_view(strokeWidth=0)
            .configure_legend(orient="top", title=None, labelColor=theme.INK, labelFont="Inter")
            .configure(background="transparent"))


def show() -> None:
    theme.page_title("Data & trends", "Campus mess waste from April to September 2026, recorded meal by meal.")
    meals = csv(CAMPUS / "waste_meals.csv")
    if meals is None:
        setup_message("The campus waste data", "cd brain\npython convert_mess.py\npython waste_model.py")
        return
    meals["date"] = pd.to_datetime(meals["date"])
    term = meals[meals["term"] == "term"]

    # headline numbers
    per_day = term.groupby("date")[["plate_waste_kg", "leftover_kg"]].sum()
    bt = csv(CAMPUS_OUT / "waste_backtest.csv")
    best = None
    if bt is not None:
        w = bt[bt["target"] == "plate_waste_kg"].groupby("model")["wape"].mean()
        w = w[~w.index.str.startswith("baseline")]
        best = (w.idxmin(), w.min()) if len(w) else None
    c = st.columns(4)
    theme.kpi(c[0], "Meals recorded", f"{len(meals):,}", f"{meals['date'].min():%d %b} to {meals['date'].max():%d %b %Y}")
    theme.kpi(c[1], "Plate waste, term day", f"{per_day['plate_waste_kg'].mean():,.0f} kg", "bin, all hostels")
    theme.kpi(c[2], "Cooked leftover, term day", f"{per_day['leftover_kg'].mean():,.0f} kg", "left in pots")
    theme.kpi(c[3], "Forecast accuracy", f"{100 * (1 - best[1]):.0f}%" if best else "n/a",
              "plate waste, months it never saw" if best else "")
    st.write("")

    # daily trend
    st.markdown("#### Daily waste")
    daily = meals.groupby("date")[["plate_waste_kg", "leftover_kg"]].sum().rolling(7, min_periods=3).mean()
    long = daily.reset_index().melt("date", var_name="what", value_name="kg").dropna()
    long["what"] = long["what"].map(TARGETS)
    line = alt.Chart(long).mark_line(strokeWidth=2.2).encode(
        x=alt.X("date:T", title=None), y=alt.Y("kg:Q", title="kg per day (7-day average)"),
        color=alt.Color("what:N", scale=COLORS, title=None, legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("date:T", format="%d %b"), "what:N", alt.Tooltip("kg:Q", format=".0f")])
    st.altair_chart(_chart(line), width="stretch")
    st.caption("Dips are vacations and semester breaks, when far fewer students eat in the mess.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### By meal, term days")
        bym = term.groupby("meal")[["plate_waste_kg", "leftover_kg"]].mean().reindex(theme.MEALS).reset_index()
        bym = bym.melt("meal", var_name="what", value_name="kg")
        bym["what"] = bym["what"].map(TARGETS)
        bym["meal"] = bym["meal"].map(theme.MEAL_LABEL)
        bar = alt.Chart(bym).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("meal:N", sort=list(theme.MEAL_LABEL.values()), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="what:N", y=alt.Y("kg:Q", title="kg per meal"), color=alt.Color("what:N", scale=COLORS, title=None, legend=alt.Legend(orient="top")),
            tooltip=["meal:N", "what:N", alt.Tooltip("kg:Q", format=".1f")])
        st.altair_chart(_chart(bar, 260), width="stretch")
    with right:
        st.markdown("#### Weekday pattern, plate waste")
        t = term.assign(weekday=term["date"].dt.day_name().str[:3])
        hm = t.groupby(["weekday", "meal"])["plate_waste_kg"].mean().reset_index()
        hm["meal"] = hm["meal"].map(theme.MEAL_LABEL)
        heat = alt.Chart(hm).mark_rect(cornerRadius=3).encode(
            x=alt.X("weekday:N", sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], title=None, axis=alt.Axis(labelAngle=0, orient="bottom")),
            y=alt.Y("meal:N", sort=list(theme.MEAL_LABEL.values()), title=None),
            color=alt.Color("plate_waste_kg:Q", title="kg", scale=alt.Scale(range=["#EEF3EC", theme.GREEN_DARK])),
            tooltip=["weekday:N", "meal:N", alt.Tooltip("plate_waste_kg:Q", format=".1f", title="kg")])
        st.altair_chart(_chart(heat, 260), width="stretch")

    # forecast
    fc = csv(CAMPUS_OUT / "waste_forecast_next7.csv")
    if fc is not None:
        st.markdown("#### Forecast for the next 7 days")
        pick = st.segmented_control("Show", list(TARGETS), default="plate_waste_kg",
                                    format_func=TARGETS.get, key="tr_target") or "plate_waste_kg"
        f = fc[fc["target"] == pick].copy()
        day = f.groupby("date")[["p50", "p80", "p90"]].sum().reset_index()
        day["date"] = pd.to_datetime(day["date"])
        band = alt.Chart(day).mark_area(opacity=.18, color=theme.GREEN).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%a %d %b")), y=alt.Y("p50:Q", title="kg per day"),
            y2="p90:Q")
        mid = alt.Chart(day).mark_line(point=alt.OverlayMarkDef(color=theme.GREEN_DARK, size=50), color=theme.GREEN_DARK, strokeWidth=2.4).encode(
            x="date:T", y="p50:Q",
            tooltip=[alt.Tooltip("date:T", format="%a %d %b"), alt.Tooltip("p50:Q", format=".0f", title="likely"),
                     alt.Tooltip("p80:Q", format=".0f", title="high"), alt.Tooltip("p90:Q", format=".0f", title="very high")])
        st.altair_chart(_chart(band + mid, 240), width="stretch")
        st.caption("Line: most likely total. Shaded band: up to the level that was not exceeded 9 times in 10 in testing.")
        with st.expander("Per meal"):
            t = f.assign(meal=f["meal"].map(theme.MEAL_LABEL)).rename(
                columns={"p50": "Likely (kg)", "p80": "High (kg)", "p90": "Very high (kg)", "weekday": "Day",
                         "date": "Date", "meal": "Meal"})
            st.dataframe(t[["Date", "Day", "Meal", "Likely (kg)", "High (kg)", "Very high (kg)"]].round(1),
                         hide_index=True, width="stretch")

    left, right = st.columns(2, gap="large")
    cats = csv(CAMPUS_OUT / "leftover_categories.csv")
    with left:
        if cats is not None:
            st.markdown("#### What is left in the pots")
            top = cats.head(10)
            bar = alt.Chart(top).mark_bar(color=theme.TURMERIC, cornerRadiusTopRight=4,
                                          cornerRadiusBottomRight=4).encode(
                x=alt.X("total_kg:Q", title="kg over the term"), y=alt.Y("item:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
                tooltip=["item:N", alt.Tooltip("total_kg:Q", format=",.0f"),
                         alt.Tooltip("share_of_leftover:Q", format=".0%", title="share")])
            st.altair_chart(_chart(bar, 380), width="stretch")
    halls = csv(CAMPUS_OUT / "halls.csv")
    with right:
        if halls is not None and len(halls):
            st.markdown("#### Hostels, cooked leftover per meal")
            names = hostels.letters_for_real(halls["hall"].tolist())
            h = halls.assign(hostel=halls["hall"].map(names))
            bar = alt.Chart(h).mark_bar(color=theme.GREEN, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                x=alt.X("mean_leftover_kg_per_meal:Q", title="kg per meal"), y=alt.Y("hostel:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                tooltip=["hostel:N", alt.Tooltip("mean_leftover_kg_per_meal:Q", format=".2f", title="kg per meal"),
                         alt.Tooltip("meals_logged:Q", title="meals")])
            st.altair_chart(_chart(bar, 380), width="stretch")
            st.caption(f"Recorded per hostel from {pd.to_datetime(halls['first_date'].min()):%d %B}.")

    if bt is not None:
        with st.expander("How accurate is the forecast?"):
            names = {"baseline_mean": "Average of past meals", "baseline_recent": "Same meal last week",
                     "lightgbm": "LightGBM", "random_forest": "Random forest", "ridge": "Ridge regression",
                     "xgboost": "XGBoost"}
            acc = bt.groupby(["target", "model"])["wape"].mean().unstack(0)
            acc = (100 * (1 - acc)).round(1).rename(columns=TARGETS)
            acc.index = acc.index.map(lambda m: names.get(m, m))
            st.dataframe(acc.sort_values(TARGETS["plate_waste_kg"], ascending=False), width="stretch")
            st.caption("Accuracy = 100% minus the average error, on July, August and September, each predicted "
                       "using only the months before it.")
