# SAMPANN streamlit page
# keep this file in the repo root (same level as vision/ and brain/)
# run with: streamlit run app.py
#
# the brain tabs just read the csv files that brain/demo.py already made,
# so they work even without the model. the last tab needs a .pt file in vision/weights/

import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from six_months_tab import show_six_months

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "brain" / "outputs"
REGISTER_FILE = HERE / "brain" / "data" / "real" / "register.csv"
WEIGHTS_DIR = HERE / "vision" / "weights"

SYNTH_MSG = "SYNTHETIC: the plate data behind this is generated, not real photos. Don't read these numbers as the real mess."

st.set_page_config(page_title="SAMPANN", layout="wide")


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path, conf):
    import measure_pairs
    return measure_pairs.YoloSegmenter(Path(path), conf=conf)


def get_runs():
    # a run = any folder inside brain/outputs that has dish_plate_waste.csv
    runs = []
    for f in OUT_DIR.glob("*/dish_plate_waste.csv"):
        runs.append(f.parent.name)
    return sorted(runs)


def check_synthetic(df, run_name):
    if "SYNTHETIC" in run_name.upper():
        return True
    if "is_synthetic" not in df.columns:
        return False
    return df["is_synthetic"].astype(str).str.lower().isin(["true", "1"]).any()


def show_register():
    st.subheader("Waste register (real)")
    st.caption("Copied by hand from the mess register photos, 12-16 Oct 2026. "
               "These kg values are real, a few readings were hard to read.")

    reg = load_csv(REGISTER_FILE)
    reg["meal_name"] = reg["date"] + " " + reg["meal"]

    # plate waste and trim waste side by side for each meal
    sub = reg[reg["record_type"].isin(["plate_waste", "trim_waste"])]
    table = sub.pivot_table(index="meal_name", columns="record_type", values="kg", aggfunc="sum")
    st.bar_chart(table, x_label="meal", y_label="kg", stack=False)

    plate = reg[reg["record_type"] == "plate_waste"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Meals", len(plate))
    col2.metric("Total plate waste (kg)", round(plate["kg"].sum(), 1))
    col3.metric("Avg plate waste per meal (kg)", round(plate["kg"].mean(), 2))
    st.caption("We don't have attendance yet, so can't get grams per person.")

    with st.expander("See full register"):
        st.dataframe(reg.drop(columns=["meal_name"]), hide_index=True)


def show_dish_waste(run, synthetic):
    st.subheader("Plate waste per dish")
    if synthetic:
        st.error(SYNTH_MSG)

    df = load_csv(OUT_DIR / run / "dish_plate_waste.csv")
    df["meal_name"] = df["date"] + " " + df["meal"]
    meal = st.selectbox("Meal", sorted(df["meal_name"].unique()))
    df = df[df["meal_name"] == meal]
    row = df.iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Bin plate waste (kg)", round(df["est_plate_waste_kg"].sum(), 2))
    col2.metric("Plates photographed", int(row["n_plates"]))
    col3.metric("Special meal", "yes" if row["is_special"] else "no")
    if row["low_sample"]:
        st.warning("Not many plates photographed for this meal (below min_plates in config.yaml), so don't trust this split much.")

    kg = df.set_index("dish")["est_plate_waste_kg"].sort_values(ascending=False)
    st.bar_chart(kg, y_label="estimated kg", horizontal=True)
    st.caption("Dishes with ';' between them are in the same vision class so we can't split them.")
    st.dataframe(df[["dish", "visual_class", "est_plate_waste_kg", "share", "method", "scale_ref"]],
                 hide_index=True)


def show_trends(run, synthetic):
    st.subheader("Trends and suggestions")
    if synthetic:
        st.error(SYNTH_MSG)

    flags = load_csv(OUT_DIR / run / "dish_flags.csv")
    counts = flags["trend"].value_counts()
    cols = st.columns(len(counts))
    i = 0
    for trend, n in counts.items():
        cols[i].metric(trend, int(n))
        i += 1
    st.caption("The thresholds in config.yaml are just first guesses for now, not tuned.")

    options = list(counts.index)
    default = ["persistent"] if "persistent" in options else options
    picked = st.multiselect("Show", options, default=default)
    flags = flags[flags["trend"].isin(picked)].sort_values("avg_waste_index", ascending=False)
    st.dataframe(flags[["dish", "slot", "trend", "suggestion", "avg_waste_kg", "avg_waste_index",
                        "class_median_index", "n_appearances", "visual_class"]], hide_index=True)


def show_split_check():
    st.subheader("How good is the split? (SYNTHETIC)")
    st.error("SYNTHETIC: this compares our split with the fake 'true' values from the generator. "
             "It only tests the method.")

    metrics_file = OUT_DIR / "SYNTHETIC_metrics.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text())
        rows = []
        for run in metrics:
            for method in ["area_share", "naive_equal_split"]:
                m = metrics[run][method]
                rows.append([run, method, m["wape"], m["mae_kg"], m["rows"]])
        st.dataframe(pd.DataFrame(rows, columns=["run", "method", "WAPE", "MAE kg", "rows"]),
                     hide_index=True)
        st.caption("WAPE = total abs error in kg / total true kg (lower is better). "
                   "Right now with 5-25 plates per meal the equal split is actually better than the area split.")

    size_file = OUT_DIR / "SYNTHETIC_sample_size.csv"
    if size_file.exists():
        size = load_csv(size_file)
        st.write("**Split error vs number of plates per meal**")
        lines = size.pivot_table(index="plates_per_meal", columns="density_used", values="area_share_wape")
        lines["equal split"] = size.groupby("plates_per_meal")["naive_equal_split_wape"].mean()
        st.line_chart(lines, x_label="plates per meal", y_label="WAPE")


def show_plate():
    st.subheader("Measure a plate (before / after)")

    weights = sorted(WEIGHTS_DIR.glob("*.pt"))
    if len(weights) == 0:
        st.info("Model not trained yet, there's no .pt file in vision/weights/. "
                "Once Colab finishes, copy sampann_seg_v1.pt into vision/weights/ and refresh.")
        return

    # measure_pairs.py is in vision/src so add that to the path
    sys.path.insert(0, str(HERE / "vision" / "src"))
    try:
        import measure_pairs
        from common import load_classes
    except ImportError as e:
        st.error(f"Couldn't import the vision code: {e}. Try: pip install -r vision/requirements.txt")
        return

    st.warning("UNVERIFIED: the baseline was trained mostly on web photos of full plates, "
               "and we haven't checked its leftover numbers against the scale yet.")

    weight_file = st.selectbox("Weights", weights, format_func=lambda p: p.name)
    conf = st.slider("Min confidence", 0.05, 0.9, 0.25, 0.05,
                     help="same as --conf in measure_pairs.py")
    col1, col2 = st.columns(2)
    meal = col1.selectbox("Meal", ["breakfast", "lunch", "dinner"])
    day = col2.date_input("Date", date.today())
    before_file = col1.file_uploader("Before photo", type=["jpg", "jpeg", "png"])
    after_file = col2.file_uploader("After photo", type=["jpg", "jpeg", "png"])
    if before_file is None or after_file is None:
        return

    try:
        model = load_model(str(weight_file), conf)
    except Exception as e:
        st.error(f"Couldn't load the model: {e}")
        return

    classes = load_classes(HERE / "classes.yaml")
    model_classes = set(model.names.values())
    food = model_classes & set(classes["emitted_classes"])
    thali = classes.get("scale_reference_class")
    if thali not in model_classes:
        thali = None
    if not food:
        st.error("This model doesn't have any of our classes from classes.yaml, wrong weights file?")
        return

    with st.spinner("Running model..."):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            measures = []
            for name, f in [("before", before_file), ("after", after_file)]:
                img_path = tmp / (name + Path(f.name).suffix.lower())
                img_path.write_bytes(f.getvalue())
                dets, shape = model(str(img_path), tmp / "overlays")
                measures.append(measure_pairs.measure_image(dets, food, thali, shape))

            pair = measure_pairs.Pair("upload", day.isoformat(), meal, "before", "after")
            status, rows = measure_pairs.rows_for_pair(pair, measures[0], measures[1], weight_file.name)

            # read the overlay images before the temp folder gets deleted
            overlays = {}
            for p in (tmp / "overlays").glob("*"):
                overlays[p.stem] = p.read_bytes()

    col1, col2 = st.columns(2)
    if "before" in overlays:
        col1.image(overlays["before"], caption="Before (with masks)")
    if "after" in overlays:
        col2.image(overlays["after"], caption="After (with masks)")

    if status["status"] != "ok":
        st.error("No food found in the before photo, can't measure this pair.")
        return

    result = pd.DataFrame(rows)
    st.dataframe(result[["visual_class", "area_before", "area_after", "leftover_fraction",
                         "confidence", "qc_flag"]], hide_index=True)
    if status["scale_ref"] == "thali":
        st.caption("Areas are a fraction of the thali.")
    else:
        st.caption("Areas are a fraction of the whole photo (no thali found).")
    st.caption("leftover_fraction = area after / area before. No grams yet, that needs the scale calibration.")


# main page
st.title("SAMPANN - mess food waste")

runs = get_runs()
run = None
synthetic = False
with st.sidebar:
    st.header("Brain run")
    if len(runs) == 0:
        st.warning("No runs found in brain/outputs. Run python demo.py inside brain/ first.")
    else:
        run = st.selectbox("Outputs folder", runs)
        synthetic = check_synthetic(load_csv(OUT_DIR / run / "dish_plate_waste.csv"), run)
        if synthetic:
            st.error("SYNTHETIC run")
        report = OUT_DIR / run / "run_report.md"
        if report.exists():
            with st.expander("run_report.md"):
                st.markdown(report.read_text())

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Waste register", "Per-dish waste", "Trends", "Split check",
                                              "Measure a plate", "Six months"])
with tab1:
    show_register()
with tab2:
    if run:
        show_dish_waste(run, synthetic)
with tab3:
    if run:
        show_trends(run, synthetic)
with tab4:
    show_split_check()
with tab5:
    show_plate()
with tab6:
    show_six_months()
