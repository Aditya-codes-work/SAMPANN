# "Six months" tab for app.py: the mess export (Apr-Sep 2026) and the normal levels.
# needs brain/mess_export.py and brain/normal_levels.py to have run (or press the button)

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
BRAIN = HERE / "brain"
CAMPUS = BRAIN / "data" / "campus"
LEVELS = BRAIN / "outputs" / "six_months"


def show_six_months():
    st.subheader("Six months, whole campus (real)")
    st.caption("From the mess waste website export, Apr-Sep 2026. These are totals for all halls "
               "together, not Tejas, and not per person (no attendance).")

    if st.button("Read the xlsx files again"):
        sys.path.insert(0, str(BRAIN))
        import normal_levels
        import mess_export
        try:
            mess_export.convert()
            normal_levels.run()
            st.success("done")
        except Exception as e:
            st.error(f"Couldn't convert: {e}")

    reg_file = CAMPUS / "campus_register.csv"
    if not reg_file.exists():
        st.info("Put the monthly xlsx files in brain/data/mess_raw/ and press the button, "
                "or run python mess_export.py and python normal_levels.py inside brain/.")
        return
    reg = pd.read_csv(reg_file)
    plate = reg[reg["record_type"] == "plate_waste"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Meals", len(plate))
    col2.metric("From", plate["date"].min())
    col3.metric("To", plate["date"].max())

    st.write("**Plate waste per meal (kg, campus)**")
    table = plate.pivot_table(index="date", columns="meal", values="kg", aggfunc="sum")
    table.index = pd.to_datetime(table.index)
    st.line_chart(table, y_label="kg")
    terms = plate.groupby("term")["kg"].agg(["count", "mean"]).round(1)
    st.caption("June-July is the summer break and summer semester. The dates are in "
               "brain/data/campus/calendar.csv: " +
               ", ".join(f"{t}: {int(r['count'])} meals, avg {r['mean']} kg" for t, r in terms.iterrows()))

    left = reg[(reg["record_type"] == "kitchen_leftover") & (reg["term"] == "term")]
    top = left.groupby("items")["kg"].sum().sort_values(ascending=False).head(12)
    st.write("**Kitchen leftover by mess category, term days (kg)**")
    st.bar_chart(top, horizontal=True, y_label="kg")
    st.caption("The mess export only has categories like 'Veg - Cooked w Gravy', not our dish names.")

    levels_file = LEVELS / "normal_levels.csv"
    check_file = LEVELS / "register_check.csv"
    if levels_file.exists():
        st.write("**Normal levels, term days**")
        levels = pd.read_csv(levels_file)
        levels = levels[levels["term"] == "term"]
        scope = st.radio("For", ["campus", "tejas"], horizontal=True)
        st.dataframe(levels[levels["scope"] == scope][["meal", "record_type", "n_meals", "p10", "median", "p90"]],
                     hide_index=True)
        st.caption("Tejas only has rows from late August, and no plate waste of its own in the export.")
    if check_file.exists():
        st.write("**Our register meals (data/real/register.csv) against the Tejas levels**")
        check = pd.read_csv(check_file)
        pick = st.multiselect("Show", ["high", "low", "normal", "no level", "not enough data"],
                              default=["high", "low"])
        st.dataframe(check[check["label"].isin(pick)], hide_index=True)
        st.caption("low = below p10, high = above p90. On photo day, a high or low meal isn't a usual day.")

    issues = CAMPUS / "export_issues.csv"
    if issues.exists():
        iss = pd.read_csv(issues)
        with st.expander(f"Problems found while converting ({len(iss)})"):
            st.dataframe(iss, hide_index=True)
