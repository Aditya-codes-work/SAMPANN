# SAMPANN

Food waste tracking for our hostel mess. We photograph thalis before and after a meal and
a segmentation model measures how much of each food is left. The mess already weighs the
plate waste bin every meal, so we use the leftover areas to split that weight across the
dishes that were served, then look for dishes that keep getting wasted.

```
classes.yaml   food classes used by both parts
vision/        segmentation model + before/after plate measurement
brain/         per-dish waste from the mess register, trends, menu suggestions
legacy/        older detection code
```

`vision` writes `pairs_processed.csv` and `plate_measurements.csv`; `brain` reads them.
That is the only link between the two.

## Status

Both parts run and have tests. The segmentation model hasn't been trained on Colab yet and
no real before/after pairs have been measured, so every result in the repo so far is
**synthetic** (anything synthetic has SYNTHETIC in its file name or an `is_synthetic` column).

## Setup

Each part has its own venv and requirements. See `vision/README.md` and `brain/README.md`.

```bash
cd vision
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
```
