"""Plate scan tab: after photo -> plate_signal rows, with an optional Gemini second opinion.

Called from app.py as show_plate_scan(folder, d). Kept in its own module so other tabs can
change app.py without conflicts.

Our side: the trained YOLOv8-seg if a .pt is in vision/weights/, otherwise the colour
heuristic (labelled as such on screen). LLM side: only when the toggle is on, Groq (default)
or Gemini; answers are cached in vision/cache/groq/ or vision/cache/gemini/ so the comparison
also runs with the network off.
"""
from __future__ import annotations

import io
import os
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
VISION = HERE / "vision"
BRAIN = HERE / "brain"
SAMPLES = VISION / "samples"
WEIGHTS_DIR = VISION / "weights"
if str(VISION / "src") not in sys.path:
    sys.path.insert(0, str(VISION / "src"))

PROTOTYPE_NOTE = ("Prototype: YOLOv8-seg trained on web photos (mask mAP50 0.681 on a de-duplicated split). "
                  "It has not seen a real mess plate yet.")
HEURISTIC_NOTE = ("No trained weights in vision/weights/, so this uses a colour heuristic, not a model. "
                  "It shows the photo -> plate_signal.csv path working; don't read its numbers as a measurement.")
LLM_NOTE = ("{service} is a second opinion, not ground truth: agreement shows the two readings are consistent, "
            "not that either is right. Only the photo is sent (re-encoded, no EXIF), and only after a face check. "
            "Free-tier inputs may be used by the provider.")
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


def _secret(name: str) -> str | None:
    try:
        v = st.secrets.get(name)
        return str(v).strip() if v else None
    except Exception:   # no secrets.toml
        return None


def _photo_id(name: str, day: str, meal: str, i: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9-]", "-", Path(name).stem)[:40]
    return f"{day}_{meal}_{stem}-{i}"


def _pick_photos() -> list[tuple[str, bytes]]:
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES) \
        if SAMPLES.exists() else []
    src = st.radio("Photos", ["Sample photos", "Upload"], horizontal=True, key="scan_src",
                   index=0 if samples else 1)
    if src == "Sample photos":
        if not samples:
            st.info("No photos in vision/samples/ yet. Add 3-5 after-plate photos there (see vision/samples/README.md).")
            return []
        chosen = st.multiselect("Sample photos", samples, default=samples[:5], format_func=lambda p: p.name,
                                key="scan_samples")
        return [(p.name, p.read_bytes()) for p in chosen]
    files = st.file_uploader("After photos (no people or faces)", type=IMAGE_TYPES,
                             accept_multiple_files=True, key="scan_upload")
    return [(f.name, f.getvalue()) for f in files or []]


def _table(rows: list[dict]) -> pd.DataFrame:
    cols = ["cls", "leftover_share", "area_frac", "leftover_level", "conf"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def show_plate_scan(folder: str, d: dict) -> None:
    st.subheader("Plate scan: after photo -> plate signal")
    try:
        import gemini_plate
        import groq_plate
        import plate_compare
    except ImportError as e:
        st.error(f"Couldn't import the vision code: {e}. Try: python -m pip install -r vision/requirements.txt")
        return

    weights = sorted(WEIGHTS_DIR.glob("*.pt"))
    c1, c2, c3 = st.columns([2, 1, 1])
    w = c1.selectbox("Our model", [None] + weights,
                     format_func=lambda p: "colour heuristic (no weights)" if p is None else p.name,
                     index=1 if weights else 0, key="scan_w")
    day = c2.date_input("Date", date.today(), key="scan_day").isoformat()
    meal = c3.selectbox("Meal", ["breakfast", "lunch", "dinner"], index=1, key="scan_meal")
    st.caption(PROTOTYPE_NOTE if w else HEURISTIC_NOTE)

    photos = _pick_photos()

    use_llm = st.toggle("Compare with an LLM", key="scan_gemini")
    api_key, offline, confirmed, service, reader, model = None, True, False, "Groq", groq_plate, None
    if use_llm:
        service = st.radio("Service", ["Groq", "Gemini"], horizontal=True, key="scan_service",
                           help="Groq: free and fast. Gemini: Google AI Studio free tier, slower, can be overloaded.")
        if service == "Groq":
            reader = groq_plate
            api_key = _secret("GROQ_API_KEY") or groq_plate.get_api_key()
            model = _secret("GROQ_MODEL") or groq_plate.get_model()
        else:
            reader = gemini_plate
            api_key = _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY") or gemini_plate.get_api_key()
            model = _secret("GEMINI_MODEL") or gemini_plate.get_model()
        g1, g2 = st.columns(2)
        offline = g1.checkbox("Offline: cached answers only", value=api_key is None, disabled=api_key is None,
                              key=f"scan_offline_{service}")
        confirmed = offline or g2.checkbox("I checked: no people, faces or names in these photos",
                                           key="scan_confirm")
        st.caption(f"{LLM_NOTE.format(service=service)} Model {model}, temperature 0, prompt "
                   f"{gemini_plate.PROMPT_VERSION}. "
                   + ("API key found." if api_key else "No API key: cached answers only."))

    if photos and st.button("Scan", type="primary", disabled=use_llm and not confirmed):
        results = []
        with st.spinner("Reading plates..."):
            for i, (name, data) in enumerate(photos):
                pid = _photo_id(name, day, meal, i)
                try:
                    status, ours, overlay = plate_compare.read_ours(data, Path(name).suffix.lower(), day, meal, pid, w)
                except Exception as e:   # e.g. the .pt won't load on this ultralytics version
                    st.error(f"Our model failed on {name}: {type(e).__name__}: {str(e)[:300]}")
                    status = {"date": day, "meal": meal, "photo_id": pid, "status": "failed", "scale_ref": "",
                              "n_classes": 0, "model_version": w.name if w else "heuristic_colour_v0"}
                    ours, overlay = [], None
                res = {"name": name, "photo_id": pid, "image": data, "overlay": overlay, "status": status,
                       "ours": ours, "gemini": None, "gemini_status": None, "gemini_error": None, "notes": [],
                       "service": service}
                if use_llm:
                    try:
                        # the person's "no people" tick covers machines where OpenCV's face check is missing
                        r = reader.read_plate(data, api_key=api_key, offline=offline, model=model,
                                              allow_unchecked_faces=confirmed)
                        res["gemini_status"], res["gemini"] = gemini_plate.to_signal_rows(r, day, meal, pid)
                        res["notes"] = r.warnings + (["cached"] if r.cached else ["live API call"])
                        if r.people_visible:
                            res["notes"].append(f"{service} says a person is visible: don't use this photo")
                        if not r.plate_visible:
                            res["notes"].append(f"{service} saw no plate")
                    except gemini_plate.GeminiError as e:
                        res["gemini_error"] = str(e)
                    except Exception as e:   # never let one photo crash the whole page
                        res["gemini_error"] = f"unexpected error: {type(e).__name__}: {str(e)[:200]}"
                results.append(res)
        st.session_state["scan_results"] = results

    results = st.session_state.get("scan_results")
    if not results:
        return

    summaries = []
    for res in results:
        st.markdown(f"**{res['name']}**")
        cols = st.columns(3 if res["gemini"] is not None or res["gemini_error"] else 2)
        cols[0].image(res["overlay"] or res["image"], caption="masks" if res["overlay"] else "photo")
        with cols[1]:
            st.caption(f"Ours ({res['status']['model_version']}): {res['status']['status']}")
            st.dataframe(_table(res["ours"]), hide_index=True)
        if len(cols) == 3:
            with cols[2]:
                if res["gemini_error"]:
                    st.warning(f"{res['service']}: {res['gemini_error']}")
                else:
                    st.caption(f"{res['service']} ({res['gemini_status']['model_version']}): {res['gemini_status']['status']}"
                               + (f" - {', '.join(res['notes'])}" if res["notes"] else ""))
                    st.dataframe(_table(res["gemini"]), hide_index=True)
        if res["gemini"] is not None:
            table, summary = plate_compare.compare(res["ours"], res["gemini"])
            with st.expander("Side by side per class"):
                st.dataframe(table, hide_index=True)
            summaries.append({"photo": res["name"], **summary})

    if summaries:
        s = pd.DataFrame(summaries)
        st.markdown(f"**Agreement, ours vs {results[0]['service']}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean |share difference|", f"{s['share_mae'].mean():.2f}")
        m2.metric("Mean class overlap (Jaccard)", f"{s['class_jaccard'].mean():.2f}")
        m3.metric("Top leftover class agrees", f"{int(s['top_class_agrees'].sum())}/{len(s)}")
        st.dataframe(s, hide_index=True)

    ours_all = pd.DataFrame([r for res in results for r in res["ours"]])
    status_all = pd.DataFrame([res["status"] for res in results])
    gem_all = pd.DataFrame([r for res in results for r in (res["gemini"] or [])])
    b1, b2, b3 = st.columns(3)
    if len(ours_all):
        b1.download_button("plate_signal.csv (ours)", ours_all.to_csv(index=False), "plate_signal.csv")
    if len(gem_all):
        fn = f"plate_signal_{results[0]['service'].lower()}.csv"
        b2.download_button(fn, gem_all.to_csv(index=False), fn)
    if d.get("synthetic"):
        b3.caption("SYNTHETIC data folder: scanned photos are not added to it.")
    elif b3.button(f"Add our rows to {folder}/plate_signal.csv"):
        _append(folder, ours_all, status_all)
        st.success(f"Added {len(status_all)} photos. Run 'Retrain now' to update the insights.")


def _append(folder: str, signal: pd.DataFrame, status: pd.DataFrame) -> None:
    # Gemini rows never go here: the brain only reads our own model's signal
    for name, new in [("plate_signal.csv", signal), ("photo_status.csv", status)]:
        if new.empty:
            continue
        new = new.astype(str).replace({"None": "", "nan": ""})
        path = BRAIN / folder / name
        if path.exists():
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            old = old[~old["photo_id"].isin(new["photo_id"])]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False)
