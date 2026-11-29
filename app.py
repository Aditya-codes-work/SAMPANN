# SAMPANN streamlit app
# keep this file in the repo root (same level as vision/ and brain/)
# run with: python -m streamlit run app.py
#
# the brain tabs need brain/retrain.py and brain/insights.py to have run on the chosen data folder
# (the "Retrain now" button in the sidebar does both). The photo tabs use the .pt in vision/weights/ if there is
# one, else a colour heuristic fallback (labelled on screen). The Gemini comparison is in ui_plate_scan.py.

import json
import re
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
BRAIN = HERE / "brain"
VISION = HERE / "vision"
WEIGHTS_DIR = VISION / "weights"
sys.path.insert(0, str(BRAIN))

import feedback  # noqa: E402
import ui_plate_scan  # noqa: E402
import ui_menu_engine  # noqa: E402
import make_menu  # noqa: E402
from clean_data import load_and_clean  # noqa: E402
from utils import load_config, out_dir  # noqa: E402

SYNTH_MSG = "SYNTHETIC: this data folder is generated, not the real mess. Don't read these numbers as results."

st.set_page_config(page_title="SAMPANN", layout="wide")


def data_folders():
    found = []
    for f in sorted(BRAIN.glob("data/**/meals.csv")):
        if "v1_format" not in str(f):
            found.append(str(f.parent.relative_to(BRAIN)))
    return found


@st.cache_data
def load_data(folder, stamp):
    # stamp changes when a csv in the folder changes, so the cache refreshes
    return load_and_clean(folder)


def folder_stamp(folder):
    return sum(p.stat().st_mtime for p in (BRAIN / folder).glob("*.csv"))


def read_if(path):
    return pd.read_csv(path) if path.exists() else None


def show_plan(folder, d, cfg):
    st.subheader("Daily quantity plan")
    if d["synthetic"]:
        st.error(SYNTH_MSG)
    import plan_day

    menu = d["menu"]
    default = date.today() + timedelta(days=1)
    if menu is not None and len(menu):
        later = menu[menu["date"] > d["production"]["date"].max()]
        if len(later):
            default = pd.Timestamp(later["date"].min()).date()
    c1, c2, c3 = st.columns(3)
    day = c1.date_input("Date", default)
    meal = c2.selectbox("Meal", cfg["meals"], index=1)
    level = c3.selectbox("Cook at", cfg["quantiles"], index=cfg["quantiles"].index(cfg["plan"]["default_level"]),
                         format_func=lambda q: f"P{int(q * 100)}")
    own_head = st.checkbox("I know the headcount")
    head = st.number_input("Headcount", min_value=1, value=400) if own_head else None
    if not st.button("Make plan"):
        return
    try:
        plan = plan_day.make_plan(folder, day.isoformat(), meal, head, level, d=d, cfg=cfg)
    except SystemExit as e:
        st.error(str(e))
        return
    st.session_state["plan"] = plan


def show_plan_table(folder, d):
    plan = st.session_state.get("plan")
    if plan is None:
        return
    st.metric("Headcount", int(plan["headcount"].iloc[0]), help=plan["headcount_source"].iloc[0])
    table = plan[["dish", "served_p50_kg", "served_p80_kg", "served_p90_kg", "cook_kg",
                  "expected_leftover_kg", "expected_bin_kg", "note"]].copy()
    table["staff_kg"] = table["cook_kg"]
    table["reason"] = ""
    edited = st.data_editor(table, hide_index=True, disabled=list(table.columns[:-2]), key="plan_editor")
    st.caption("P50 = half the time students take less than this. cook_kg is the line you picked. "
               "Change staff_kg if you want to cook a different amount; it's saved as feedback.")
    if st.button("Save my changes"):
        rows = []
        for r, e in zip(plan.itertuples(), edited.itertuples()):
            if abs(e.staff_kg - r.cook_kg) > 0.05:
                rows.append({"date": r.date, "meal": r.meal, "dish": r.dish, "suggested_kg": r.cook_kg,
                             "staff_kg": e.staff_kg, "reason": e.reason})
        if rows:
            feedback.add_overrides(folder, d["synthetic"], rows)
            st.success(f"saved {len(rows)} changes")
        else:
            st.info("nothing changed")


def show_menu(folder, d, cfg):
    st.subheader("Next month's menu draft")
    if d["synthetic"]:
        st.error(SYNTH_MSG)
    last = d["production"]["date"].max()
    nxt = (pd.Timestamp(last).to_period("M") + 1).strftime("%Y-%m")
    month = st.text_input("Month (YYYY-MM)", nxt)
    if st.button("Make draft"):
        with st.spinner("Picking dishes..."):
            try:
                draft, summary = make_menu.make_draft(folder, month, d=d, cfg=cfg)
            except SystemExit as e:
                st.error(str(e))
                return
        st.session_state["draft"] = (month, draft)
    if "draft" not in st.session_state:
        return
    month, draft = st.session_state["draft"]
    md = out_dir(BRAIN / folder, d["synthetic"]) / f"menu_draft_{month}.md"
    if md.exists():
        with st.expander("Draft notes and estimated waste", expanded=True):
            st.markdown(md.read_text())
    st.caption("Edit the dish names, add or delete rows, then approve. Staples are dishes served almost every day.")
    edited = st.data_editor(draft[["date", "weekday", "meal", "category", "dish", "staple", "waste_per_head_g",
                                   "served_per_head_g", "times_served_before"]],
                            hide_index=True, num_rows="dynamic", key="menu_editor")
    reason = st.text_input("Reason for the changes (optional)")
    if st.button("Approve this menu"):
        n = make_menu.approve(folder, month, draft, edited.dropna(subset=["dish"]), reason)
        st.success(f"menu for {month} saved to menu.csv, {n} edits saved as feedback")
        load_data.clear()


def show_insights(folder, d):
    st.subheader("Waste insights")
    if d["synthetic"]:
        st.error(SYNTH_MSG)
    out = out_dir(BRAIN / folder, d["synthetic"])
    flags = read_if(out / "dish_flags.csv")
    if flags is None:
        st.info("No insights yet. Press 'Retrain now' in the sidebar.")
        return
    counts = flags["flag"].value_counts()
    cols = st.columns(max(len(counts), 1))
    for i, (name, n) in enumerate(counts.items()):
        cols[i].metric(name, int(n))
    picked = st.multiselect("Show flags", list(counts.index), default=list(counts.index))
    st.dataframe(flags[flags["flag"].isin(picked)][["dish", "meal", "flag", "detail", "first_alarm"]], hide_index=True)
    why = read_if(out / "shap_flagged.csv")
    if why is not None and len(why):
        with st.expander("Why the model expected what it did (SHAP)"):
            st.dataframe(why, hide_index=True)

    st.write("**Bin waste per dish, register only**")
    rates = read_if(out / "bin_rates.csv")
    if rates is not None:
        top = rates[~rates["low_data"]].head(15).set_index("dish")["bin_rate"]
        st.bar_chart(top, horizontal=True, y_label="share of served kg in the bin")
        st.caption("Dishes in an inseparable group are always served together, so the register can't split them.")

    st.write("**Register only vs vision assisted (side by side)**")
    agree = read_if(out / "bin_agreement.csv")
    sbs = read_if(out / "bin_side_by_side.csv")
    if sbs is None:
        st.info("No plate_signal.csv in this data folder yet, so only the register-only split exists.")
    else:
        st.dataframe(agree, hide_index=True)
        meals = sorted((sbs["date"] + " " + sbs["meal"]).unique())
        pick = st.selectbox("Meal", meals, index=len(meals) - 1)
        one = sbs[(sbs["date"] + " " + sbs["meal"]) == pick]
        st.dataframe(one[["vision_class", "dishes", "bin_kg_register_only", "bin_kg_vision", "diff_kg",
                          "mean_leftover_level", "plates_with_leftover", "n_plates"]], hide_index=True)
        st.caption("There is no true answer per dish on real data, so this shows agreement, not accuracy.")

    report = out / "retrain_report.md"
    if report.exists():
        with st.expander("Model backtests (retrain_report.md)"):
            st.markdown(report.read_text())
    shap = read_if(out / "shap_global.csv")
    if shap is not None:
        with st.expander("What moves the demand forecast (SHAP)"):
            st.bar_chart(shap.set_index("feature")["mean_abs_effect_g_per_head"], horizontal=True)


def show_after_photo(folder, d):
    st.subheader("After photos -> plate signal")
    script = VISION / "src" / "leftover_signal.py"
    weights = sorted(WEIGHTS_DIR.glob("*.pt"))
    if not script.exists():
        st.info("vision/src/leftover_signal.py is missing.")
        return
    if not weights:
        st.info(ui_plate_scan.HEURISTIC_NOTE + " Copy the .pt from Colab into vision/weights/ to use the model.")
    if d["synthetic"]:
        st.warning("This is a SYNTHETIC data folder. Real photos are not added to it; pick data/real in the sidebar.")
        return
    w = st.selectbox("Weights", weights, format_func=lambda p: p.name) if weights else None
    c1, c2 = st.columns(2)
    day = c1.date_input("Date", date.today(), key="photo_day")
    meal = c2.selectbox("Meal", ["breakfast", "lunch", "dinner"], key="photo_meal")
    files = st.file_uploader("After photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if not files or not st.button("Run vision"):
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        photos = tmp / "photos"
        photos.mkdir()
        for i, f in enumerate(files):
            # name them like the camera rule so photo_id is unique: date_meal_id_after
            stem = re.sub(r"[^A-Za-z0-9-]", "-", Path(f.name).stem) + f"-{i}"
            (photos / f"{day.isoformat()}_{meal}_{stem}_after{Path(f.name).suffix.lower()}").write_bytes(f.getvalue())
        cmd = [sys.executable, str(script), "--photos", str(photos), "--out", str(tmp / "out"),
               "--date", day.isoformat(), "--meal", meal] + (["--weights", str(w)] if w else [])
        with st.spinner("Running the model..."):
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(VISION))
        if res.returncode != 0:
            st.error("leftover_signal.py failed:\n" + res.stderr[-2000:])
            return
        if res.stderr:
            st.caption(res.stderr[-1000:])
        added = 0
        for name in ["plate_signal.csv", "photo_status.csv"]:
            new = pd.read_csv(tmp / "out" / name, dtype=str, keep_default_na=False)
            path = BRAIN / folder / name
            if path.exists():
                old = pd.read_csv(path, dtype=str, keep_default_na=False)
                old = old[~old["photo_id"].isin(new["photo_id"])]
                new = pd.concat([old, new], ignore_index=True)
            new.to_csv(path, index=False)
            if name == "photo_status.csv":
                added = len(files)
        signal = pd.read_csv(tmp / "out" / "plate_signal.csv")
    st.success(f"added {added} photos to {folder}/plate_signal.csv. Run 'Retrain now' to update the insights.")
    st.dataframe(signal, hide_index=True)
    if signal["leftover_level"].isna().all():
        st.caption("leftover_level is blank until vision/src/make_reference.py has been run (see GUIDE.md).")
    load_data.clear()


def show_log(folder, d, cfg):
    st.subheader("Log what was cooked and wasted")
    if d["synthetic"]:
        st.warning("This is a SYNTHETIC data folder. Pick data/real in the sidebar to log real meals.")
        return
    c1, c2 = st.columns(2)
    day = c1.date_input("Date", date.today(), key="log_day").isoformat()
    meal = c2.selectbox("Meal", cfg["meals"], key="log_meal")
    c1, c2, c3 = st.columns(3)
    head = c1.number_input("Headcount (plates)", min_value=0, value=0)
    bin_kg = c2.number_input("Bin kg (plate scraps)", min_value=0.0, value=0.0, step=0.1)
    special = c3.text_input("Special day (blank if normal)", "")
    dishes = []
    if d["menu"] is not None:
        dishes = d["menu"][(d["menu"]["date"] == day) & (d["menu"]["meal"] == meal)]["dish"].tolist()
    table = pd.DataFrame({"dish": dishes, "cooked_kg": [None] * len(dishes), "leftover_kg": [None] * len(dishes)})
    st.caption("Dishes come from menu.csv for that day. Add rows for anything else that was served.")
    rows = st.data_editor(table, hide_index=True, num_rows="dynamic", key="log_editor")
    if not st.button("Save"):
        return
    rows = rows.dropna(subset=["dish"])
    if head <= 0 or rows.empty:
        st.error("Enter the headcount and at least one dish.")
        return
    data = BRAIN / folder
    meals = pd.read_csv(data / "meals.csv", dtype=str, keep_default_na=False)
    prod = pd.read_csv(data / "production.csv", dtype=str, keep_default_na=False)
    meals = meals[~((meals["date"] == day) & (meals["meal"] == meal))]
    prod = prod[~((prod["date"] == day) & (prod["meal"] == meal))]
    new_meal = pd.DataFrame([{"date": day, "meal": meal, "headcount": head, "bin_kg": bin_kg, "special_day": special}])
    new_prod = rows.assign(date=day, meal=meal)[["date", "meal", "dish", "cooked_kg", "leftover_kg"]]
    pd.concat([meals, new_meal], ignore_index=True).to_csv(data / "meals.csv", index=False)
    pd.concat([prod, new_prod], ignore_index=True).to_csv(data / "production.csv", index=False)
    st.success(f"saved {day} {meal} ({len(new_prod)} dishes). If it was already there, it was replaced.")
    load_data.clear()


def show_plate():
    # same as the baseline app: one before/after pair, areas only
    st.subheader("Measure a plate (before / after)")
    weights = sorted(WEIGHTS_DIR.glob("*.pt"))
    if len(weights) == 0:
        st.info("Model not trained yet, there's no .pt file in vision/weights/.")
        return
    sys.path.insert(0, str(VISION / "src"))
    try:
        import measure_pairs
    except ImportError as e:
        st.error(f"Couldn't import the vision code: {e}. Try: python -m pip install -r vision/requirements.txt")
        return
    import yaml
    weight_file = st.selectbox("Weights", weights, format_func=lambda p: p.name, key="pair_w")
    conf = st.slider("Min confidence", 0.05, 0.9, 0.25, 0.05)
    col1, col2 = st.columns(2)
    meal = col1.selectbox("Meal", ["breakfast", "lunch", "dinner"], key="pair_meal")
    day = col2.date_input("Date", date.today(), key="pair_day")
    before_file = col1.file_uploader("Before photo", type=["jpg", "jpeg", "png"])
    after_file = col2.file_uploader("After photo", type=["jpg", "jpeg", "png"])
    if before_file is None or after_file is None:
        return
    model = measure_pairs.YoloSegmenter(Path(weight_file), conf=conf)
    classes = yaml.safe_load(open(HERE / "classes.yaml"))
    names = set(model.names.values())
    food = names & set(classes["emitted_classes"])
    thali = classes.get("scale_reference_class")
    thali = thali if thali in names else None
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        measures = []
        for name, f in [("before", before_file), ("after", after_file)]:
            p = tmp / (name + Path(f.name).suffix.lower())
            p.write_bytes(f.getvalue())
            dets, shape = model(str(p), tmp / "overlays")
            measures.append(measure_pairs.measure_image(dets, food, thali, shape))
        pair = measure_pairs.Pair("upload", day.isoformat(), meal, "before", "after")
        status, rows = measure_pairs.rows_for_pair(pair, measures[0], measures[1], weight_file.name)
        overlays = {p.stem: p.read_bytes() for p in (tmp / "overlays").glob("*")}
    if "before" in overlays:
        col1.image(overlays["before"], caption="Before (with masks)")
    if "after" in overlays:
        col2.image(overlays["after"], caption="After (with masks)")
    if status["status"] != "ok":
        st.error("No food found in the before photo.")
        return
    st.dataframe(pd.DataFrame(rows)[["visual_class", "area_before", "area_after", "leftover_fraction",
                                     "confidence", "qc_flag"]], hide_index=True)


def show_campus():
    # campus waste mode: the mess export, no headcount and no cooked kg (see brain/waste_model.py)
    st.subheader("Campus waste (mess export)")
    campus = BRAIN / "data" / "campus"
    raw = BRAIN / "data" / "mess_raw"
    out = out_dir(campus, False)
    st.caption("REAL data, whole campus. All kg are totals for all halls, not per head. There is no "
               "cooking plan here because the export has no cooked kg.")
    if st.button("Convert and retrain campus models"):
        import convert_mess
        import waste_model
        with st.spinner("Converting the xlsx files and backtesting (under a minute)..."):
            try:
                convert_mess.convert(raw, campus)
                waste_model.run(campus)
                st.success("done")
            except SystemExit as e:
                st.error(str(e))
    meals_file = campus / "waste_meals.csv"
    champ_file = out_dir(campus, False, "models") / "waste_champion.json"
    if not meals_file.exists() or not champ_file.exists():
        st.info(f"Put the monthly xlsx files in {raw} and press the button above.")
        return
    meals = pd.read_csv(meals_file)
    champ = json.loads(champ_file.read_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("Meals", len(meals), help=f"{meals['date'].min()} to {meals['date'].max()}")
    c2.metric("Plate waste model", champ["plate_waste_kg"]["model"], f"WAPE {champ['plate_waste_kg']['wape']}",
              delta_color="off")
    c3.metric("Leftover model", champ["leftover_kg"]["model"], f"WAPE {champ['leftover_kg']['wape']}",
              delta_color="off")

    st.write("**Next 7 days (campus kg)**")
    fc = read_if(out / "waste_forecast_next7.csv")
    if fc is not None:
        pick = st.radio("Show", ["plate_waste_kg", "leftover_kg"], horizontal=True,
                        format_func=lambda t: "Plate waste (bin)" if t == "plate_waste_kg" else "Cooked leftover (pots)")
        st.dataframe(fc[fc["target"] == pick].drop(columns="target"), hide_index=True)
        st.caption("p50 = middle guess. p80 / p90 = actual was below this line 80% / 90% of the time in the backtests.")

    st.write("**Per day, all meals**")
    daily = meals.groupby("date")[["plate_waste_kg", "leftover_kg"]].sum()
    daily.index = pd.to_datetime(daily.index)
    st.line_chart(daily, y_label="kg per day")
    terms = meals.groupby("term")["plate_waste_kg"].agg(["count", "mean"]).round(1)
    st.caption("Parts of the year come from data/campus/calendar.csv: " +
               ", ".join(f"{t} {int(r['count'])} meals, {r['mean']} kg per meal" for t, r in terms.iterrows()))

    cats = read_if(out / "leftover_categories.csv")
    if cats is not None:
        st.write("**Cooked leftover by category (term days)**")
        st.bar_chart(cats.head(12).set_index("item")["total_kg"], horizontal=True, y_label="kg")
    halls = read_if(out / "halls.csv")
    if halls is not None and len(halls):
        st.write("**Halls, leftover kg per meal (from late August)**")
        st.dataframe(halls, hide_index=True)
    fl = read_if(out / "leftover_flags.csv")
    if fl is not None and len(fl):
        st.write("**Leftover flags**")
        st.dataframe(fl[["item", "meal", "flag", "detail"]], hide_index=True)
    report = out / "waste_report.md"
    if report.exists():
        with st.expander("Full report with backtests (waste_report.md)"):
            st.markdown(report.read_text())
    issues = read_if(campus / "issues.csv")
    if issues is not None and len(issues):
        with st.expander(f"Conversion issues ({len(issues)})"):
            st.dataframe(issues, hide_index=True)


# main page
st.title("SAMPANN - mess food waste")
cfg = load_config()
folders = data_folders()
with st.sidebar:
    st.header("Data")
    if not folders:
        st.error("No data folder with meals.csv found under brain/data/.")
        st.stop()
    folder = st.selectbox("Data folder", folders)
    if st.session_state.get("folder") != folder:
        # a plan or draft from another folder must not show up here
        st.session_state.pop("plan", None)
        st.session_state.pop("draft", None)
        st.session_state["folder"] = folder
    try:
        d = load_data(folder, folder_stamp(folder))
    except Exception as e:
        st.error(f"Couldn't load {folder}: {e}")
        st.stop()
    if d["synthetic"]:
        st.error("SYNTHETIC data")
    st.write(f"{d['meals']['date'].min()} to {d['meals']['date'].max()}, {len(d['meals'])} meals")
    issues = d["issues"]
    if len(issues):
        with st.expander(f"Data issues ({len(issues)})"):
            st.dataframe(issues, hide_index=True)
    champ = out_dir(BRAIN / folder, d["synthetic"], "models") / "champion.json"
    if champ.exists():
        c = json.loads(champ.read_text())
        st.caption(f"Models {c['version']}: headcount {c['headcount']['model']}, demand {c['demand']['model']}")
    else:
        st.warning("No trained models for this folder yet.")
    if st.button("Retrain now"):
        import insights
        import retrain
        with st.spinner("Backtesting and training (a minute or two)..."):
            try:
                retrain.retrain(folder)
                insights.run(folder)
                st.success("done")
            except SystemExit as e:
                st.error(str(e))

# tabs in demo order: the loop first, then the older per-module tabs
names = ["Overview", "Forecast (real)", "Menu planner", "Log actuals", "Plate scan + Gemini", "Waste insights",
         "Is the synthetic data honest?", "Compare menus with Gemini", "Daily plan", "Menu draft (v2)",
         "After photos", "Measure a plate"]
tabs = dict(zip(names, st.tabs(names)))
with tabs["Overview"]:
    ui_menu_engine.show_overview()
with tabs["Forecast (real)"]:
    show_campus()
with tabs["Menu planner"]:
    ui_menu_engine.show_menu_planner(cfg)
with tabs["Log actuals"]:
    show_log(folder, d, cfg)
with tabs["Plate scan + Gemini"]:
    ui_plate_scan.show_plate_scan(folder, d)
with tabs["Waste insights"]:
    show_insights(folder, d)
with tabs["Is the synthetic data honest?"]:
    ui_menu_engine.show_synth_check(cfg)
with tabs["Compare menus with Gemini"]:
    ui_menu_engine.show_gemini_menu(cfg)
with tabs["Daily plan"]:
    show_plan(folder, d, cfg)
    show_plan_table(folder, d)
with tabs["Menu draft (v2)"]:
    show_menu(folder, d, cfg)
with tabs["After photos"]:
    show_after_photo(folder, d)
with tabs["Measure a plate"]:
    show_plate()
