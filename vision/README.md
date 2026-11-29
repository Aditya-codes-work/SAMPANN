# vision

Segmentation model for thali photos. Training runs on Colab; everything else runs on a
laptop CPU. The step-by-step guide is GUIDE_vision.md.

```
src/prelabel.py              photos -> draft masks that CVAT can import
src/check_labels.py          check a labelled dataset before training
src/split_by_day.py          mess photos split by whole days, web photos in train only
src/remap_labels.py          map the old Roboflow classes to classes.yaml
src/dedupe_split.py          group augmented copies of a web photo, re-split
src/eval_report.py           per-class and ablation tables from the Colab runs
src/leftover_signal.py       after photo -> plate_signal.csv (live use; no --weights = colour heuristic)
src/heuristic_segmenter.py   colour fallback when there is no trained .pt (not a model)
src/gemini_plate.py          optional Gemini second opinion, cached, -> plate_signal_gemini.csv
src/groq_plate.py            optional Groq second opinion (default in the app), same prompt and cache rules
src/plate_compare.py         our reading vs Gemini's on the same photo
src/make_reference.py        normal serving area per class, from before photos
src/select_for_labelling.py  least-confident photos to label next
src/audit_check.py           vision signal vs weighed after plates
src/measure_pairs.py         before/after pairs -> leftover fraction (development)
src/make_synthetic.py        SYNTHETIC pair CSVs for testing brain/
config/serving_reference.csv normal serving areas (blank until make_reference.py is run)
notebooks/train_seg_colab.ipynb   web-only vs web+mess, 3 seeds each
weights/                     put the trained .pt here (not committed)
samples/                     demo photos for the Plate scan tab (see samples/README.md)
cache/gemini/, cache/groq/   cached LLM answers, so the comparison runs offline
```

## Setup

```bash
cd vision
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest tests         # 62 tests
```

## plate_signal.csv (read by brain/)

One row per photo and class found:
`date, meal, photo_id, cls, area_frac, leftover_level, leftover_share, conf, model_version`

- area_frac: class area / thali area, or / photo area when no thali was found
- leftover_level: 0 none, 1 little, 2 half, 3 most, against the class's normal serving area.
  Blank until config/serving_reference.csv has values.
- leftover_share: class area / all food area in the photo, sums to 1 per photo

photo_status.csv has one row per photo (status ok / empty / failed, scale_ref thali / image).
An empty plate has no rows in plate_signal.csv, so count plates from photo_status.csv.

## No weights? Gemini?

Without a .pt in weights/, `leftover_signal.py` and the app fall back to a colour heuristic
(model_version `heuristic_colour_v0`). It keeps the photo -> plate_signal.csv -> brain path
running for the demo, but it is not a measurement: it can't see curd, "other" or the thali.

The "Plate scan + Gemini" tab in the app can send the same photo to Gemini (Google AI
Studio free tier, Flash, temperature 0, fixed prompt and JSON schema). Put the key in
`.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) or the GEMINI_API_KEY
environment variable; both are gitignored/never committed. Every answer is cached in
cache/gemini/, so a photo goes to Google at most once. Only the photo is sent, re-encoded
without EXIF, and it is refused if OpenCV finds a face. Gemini rows go to
plate_signal_gemini.csv, never into the brain's plate_signal.csv. It is a second opinion:
agreement is not accuracy.

Groq is the default choice in the tab (free, usually a few seconds per photo). Put
GROQ_API_KEY (from console.groq.com/keys) in the same secrets file; GROQ_MODEL overrides the
model if Groq retires the default. Same prompt, face check, cache and output columns as
Gemini; its rows go to plate_signal_groq.csv.

## What has been checked

- 62 unit tests on small made-up masks and files.
- An end-to-end run on SYNTHETIC toy images (coloured shapes, not food): the notebook's
  training loop with real Ultralytics 8.4 on CPU (YOLOv8n-seg, 4 epochs, 2 setups x 2 seeds),
  then eval_report, prelabel, check_labels on the drafts, measure_pairs, make_reference,
  leftover_signal, audit_check and select_for_labelling. That shows the code runs with the real
  library; the scores mean nothing.
- Not checked: importing the draft zip into CVAT and exporting from it, the Colab-only cells
  (Drive mount, Roboflow), and anything on real mess photos.
