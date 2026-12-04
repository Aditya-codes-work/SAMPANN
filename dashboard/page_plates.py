"""02 Plate scan: after-meal plates read by our model, checked against an LLM, drawn as a thali."""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from . import theme, thali
from .common import VISION, csv, world_dir, world_ready

SAMPLES = VISION / "samples"
WEIGHTS = VISION / "weights"
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


def _secret(name: str) -> str | None:
    try:
        v = st.secrets.get(name)
        return str(v).strip() if v else None
    except Exception:
        return None


def _thali(rows, title=""):
    st.markdown(thali.svg(rows, title, width=340), unsafe_allow_html=True)


def show() -> None:
    theme.page_title("Plate scan", "What students leave on their plates, read from after-meal photos.")
    mode = st.segmented_control("View", ["Scan photos", "Meal summary"], default="Scan photos",
                                key="pl_mode") or "Scan photos"
    if mode == "Scan photos":
        scan()
    else:
        meal_summary()


# ------------------------------------------------------------------ scan photos
def _photos() -> list[tuple[str, bytes]]:
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES
                     and not p.name.upper().startswith("SYNTHETIC")) if SAMPLES.exists() else []
    src = st.radio("Photos", ["Saved photos", "Upload"], horizontal=True, key="pl_src",
                   index=0 if samples else 1, label_visibility="collapsed")
    if src == "Saved photos":
        if not samples:
            st.info("Add after-meal plate photos to vision/samples/, or upload them here.")
            return []
        chosen = st.multiselect("Photos", samples, default=samples[:3], format_func=lambda p: p.stem,
                                key="pl_samples", label_visibility="collapsed")
        return [(p.name, p.read_bytes()) for p in chosen]
    files = st.file_uploader("After-meal plate photos", type=IMAGE_TYPES, accept_multiple_files=True,
                             key="pl_upload", label_visibility="collapsed")
    return [(f.name, f.getvalue()) for f in files or []]


def scan() -> None:
    try:
        import gemini_plate
        import groq_plate
        import plate_compare
    except ImportError as e:
        st.error(f"The photo tools aren't installed: {e}. Run: python -m pip install -r vision/requirements.txt")
        return

    weights = sorted(WEIGHTS.glob("*.pt"))
    w = weights[0] if weights else None
    photos = _photos()

    c1, c2, c3 = st.columns([1.2, 1, 1.4], vertical_alignment="bottom")
    use_llm = c1.toggle("Check with an LLM", key="pl_llm")
    service, reader, key, model, offline, ok = "Groq", groq_plate, None, None, True, True
    if use_llm:
        service = c2.selectbox("Service", ["Groq", "Gemini"], key="pl_service", label_visibility="collapsed")
        if service == "Groq":
            reader, key = groq_plate, _secret("GROQ_API_KEY") or groq_plate.get_api_key()
            model = _secret("GROQ_MODEL") or groq_plate.get_model()
        else:
            reader, key = gemini_plate, _secret("GEMINI_API_KEY") or gemini_plate.get_api_key()
            model = _secret("GEMINI_MODEL") or gemini_plate.get_model()
        offline = key is None
        ok = c3.checkbox("No people or faces in these photos", key="pl_ok", value=offline, disabled=offline)

    if photos and st.button("Scan plates", type="primary", disabled=use_llm and not ok):
        day, meal = date.today().isoformat(), "lunch"
        results = []
        bar = st.progress(0.0, text="Reading plates")
        for i, (name, data) in enumerate(photos):
            pid = f"{day}_{meal}_{re.sub(r'[^A-Za-z0-9-]', '-', Path(name).stem)[:40]}-{i}"
            res = {"name": Path(name).stem, "image": data, "overlay": None, "ours": [], "llm": None,
                   "llm_error": None, "service": service, "model_ours": w.name if w else "colour heuristic"}
            try:
                _, res["ours"], res["overlay"] = plate_compare.read_ours(data, Path(name).suffix.lower(), day,
                                                                         meal, pid, w)
            except Exception as e:
                res["ours_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            if use_llm:
                bar.progress((i + .5) / len(photos), text=f"Asking {service} about photo {i + 1} of {len(photos)}")
                try:
                    r = reader.read_plate(data, api_key=key, offline=offline, model=model, allow_unchecked_faces=ok)
                    _, res["llm"] = gemini_plate.to_signal_rows(r, day, meal, pid)
                    res["llm_model"] = r.model_version.split(":", 1)[-1]
                except gemini_plate.GeminiError as e:
                    res["llm_error"] = str(e)
                except Exception as e:
                    res["llm_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            bar.progress((i + 1) / len(photos), text=f"Photo {i + 1} of {len(photos)} done")
            results.append(res)
        bar.empty()
        st.session_state["pl_results"] = results

    results = st.session_state.get("pl_results")
    if not results:
        return
    summaries = []
    for res in results:
        st.markdown(f"#### {res['name']}")
        has_llm = res["llm"] is not None or res["llm_error"]
        cols = st.columns(3 if has_llm else 2, gap="medium")
        cols[0].image(res["overlay"] or res["image"], width="stretch")
        with cols[1]:
            st.markdown(f"**Our model** <span style='color:{theme.MUTED}'>· {res['model_ours']}</span>",
                        unsafe_allow_html=True)
            if res.get("ours_error"):
                st.warning(res["ours_error"])
            _thali(res["ours"])
        if has_llm:
            with cols[2]:
                st.markdown(f"**{res['service']}** <span style='color:{theme.MUTED}'>· {res.get('llm_model', '')}"
                            "</span>", unsafe_allow_html=True)
                if res["llm_error"]:
                    st.warning(res["llm_error"])
                else:
                    _thali(res["llm"])
        if res["llm"] is not None:
            table, s = plate_compare.compare(res["ours"], res["llm"])
            summaries.append({"Photo": res["name"], **s})
            with st.expander("Numbers per food"):
                t = table.assign(food=table["class"].map(theme.FOOD_LABEL)).rename(columns={
                    "food": "Food", "ours_share": "Ours: share of leftover", "gemini_share": f"{res['service']}: share",
                    "share_diff": "Difference"})
                st.dataframe(t[["Food", "Ours: share of leftover", f"{res['service']}: share", "Difference"]],
                             hide_index=True, width="stretch")
    if summaries:
        s = pd.DataFrame(summaries)
        st.markdown("#### Agreement")
        c = st.columns(3)
        theme.kpi(c[0], "Same foods found", f"{100 * s['class_jaccard'].mean():.0f}%", "overlap of food types")
        theme.kpi(c[1], "Share difference", f"{s['share_mae'].mean():.2f}", "0 = identical split")
        theme.kpi(c[2], "Main leftover agrees", f"{int(s['top_class_agrees'].sum())} of {len(s)}", "photos")


# ------------------------------------------------------------------ meal summary (recorded plate signal)
def meal_summary() -> None:
    if not world_ready():
        st.info("No plate records yet.")
        return
    sig = csv(world_dir() / "plate_signal.csv")
    status = csv(world_dir() / "photo_status.csv")
    if sig is None or status is None or sig.empty:
        st.info("No plate records yet.")
        return
    days = sorted(sig["date"].unique())
    c1, c2 = st.columns([1, 1])
    day = c1.selectbox("Date", days[::-1], key="pl_day",
                       format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
    meal = c2.segmented_control("Meal", theme.MEALS, default="lunch", format_func=theme.MEAL_LABEL.get,
                                key="pl_meal") or "lunch"
    s = sig[(sig["date"] == day) & (sig["meal"] == meal)]
    st_ = status[(status["date"] == day) & (status["meal"] == meal)]
    if st_.empty:
        st.info("No plates were photographed for this meal.")
        return
    n = len(st_)
    n_left = int((st_["status"] == "ok").sum())
    per_photo = s.pivot_table(index="photo_id", columns="cls", values="leftover_level", aggfunc="max")
    avg = per_photo.reindex(st_["photo_id"]).fillna(0).mean()
    c = st.columns(3)
    theme.kpi(c[0], "Plates photographed", f"{n}", "random sample at the return counter")
    theme.kpi(c[1], "Plates with food left", f"{n_left} of {n}", f"{100 * n_left / n:.0f}%")
    top = avg.idxmax() if len(avg) else None
    theme.kpi(c[2], "Most often left", theme.FOOD_LABEL.get(top, "-") if top else "-", "by average amount")
    st.write("")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("**The average plate**")
        _thali([{"cls": k, "leftover_level": float(v)} for k, v in avg.items() if v > 0])
    with right:
        st.markdown("**Some plates from this meal**")
        ids = st_["photo_id"].tolist()[:6]
        grid = st.columns(3)
        for i, pid in enumerate(ids):
            rows = s[s["photo_id"] == pid][["cls", "leftover_level", "area_frac"]].to_dict("records")
            grid[i % 3].markdown(thali.svg(rows, width=150), unsafe_allow_html=True)
