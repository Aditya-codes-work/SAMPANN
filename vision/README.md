# vision

Segmentation model for thali photos. Given a before and an after photo of the same plate,
it measures the area of each food class in both and writes the leftover fraction per class.
Training runs on Colab; measuring runs on a laptop CPU.

```
src/remap_labels.py     map the old Roboflow classes to classes.yaml
src/dedupe_split.py     group augmented copies of a photo, re-split train/valid/test
src/measure_pairs.py    before/after photos -> pairs_processed.csv, plate_measurements.csv
src/make_synthetic.py   SYNTHETIC version of those two CSVs (for testing brain/)
notebooks/train_seg_colab.ipynb   train YOLOv8s-seg and score the test split
weights/                put the trained .pt here (not committed)
```

## Setup

```bash
cd vision
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests         # 16 tests
```

## Training (Colab)

1. Open `notebooks/train_seg_colab.ipynb` in Colab and switch the runtime to a T4 GPU.
2. Set `REPO_URL` (or upload `sampann.zip` to Drive), and choose Roboflow or `dataset.zip`
   on Drive as the dataset source.
3. Run all. Everything is saved to `MyDrive/sampann_vision/`: `split_report.json`,
   `test_metrics.json` and the weights `sampann_seg_v1.pt`. Put the weights in `weights/`.

If Colab disconnects, re-run sections 1-4 and then the resume cell.

The data prep steps can also be run locally:

```bash
python src/remap_labels.py --src data/finallldataset --dst data/remapped
python src/dedupe_split.py --src data/remapped --dst data/clean    # --no-phash = name only, faster
```

## Measuring plate pairs

Name the photos `<date>_<meal>_<id>_before.jpg` / `_after.jpg`, e.g.
`2026-10-17_lunch_P001_before.jpg` (WhatsApp strips the photo date, so it has to be in the
name). Meal is breakfast, lunch or dinner.

```bash
python src/measure_pairs.py --weights weights/sampann_seg_v1.pt --photos-dir data/pairs \
    --out outputs --overlays outputs/overlays
```

You can also pass a CSV with `--pairs` (columns: pair_id, date, meal, before_img, after_img,
is_synthetic). `--overlays` saves each photo with its masks drawn so you can check it by eye.

`qc_flag` is `low_conf` when mean confidence is under `--low-conf` (0.5) and
`after_gt_before` when there is more food area after than before. `scale_ref = image` means
no thali was detected, so areas are a fraction of the whole photo. That's the case for every
row until we label and train a `thali` class.

## SYNTHETIC test data

```bash
python src/make_synthetic.py --out outputs/synthetic
python src/make_synthetic.py --meals ../brain/data/real/register.csv --out outputs/synthetic
```

Rows have `is_synthetic = true` and `model_version = SYNTHETIC`. `synthetic_truth.csv` has the
leftover fractions that were used to generate them.

## What has been checked

- The 4 label files we have remap correctly and are all polygons.
- Two of the 4 sample images are the same photo, mirrored and rotated. Plain pHash missed it
  (distance 20); the rotation-aware hash catches it (distance 4).
- A YOLOv8n-seg trained for 3 epochs on those 4 images ran through `measure_pairs.py` on CPU
  end to end. That only shows the code runs; the numbers mean nothing.
- The Colab-only cells (Drive mount, Roboflow download) haven't been run yet.

## Limitations

- The training images are mostly web photos of full plates, so test mAP shows how well the
  model recognises food, not how well it measures leftovers. That needs real before/after
  pairs with leftover estimates by eye.
- No thali labels yet, so photos taken from different distances aren't comparable.
- Peel and shells aren't excluded.
- Dal vs brown gravy sabzi is the hardest pair to tell apart.
- Some dataset images look like Adobe Stock previews, which could be a licence problem if
  we publish.
