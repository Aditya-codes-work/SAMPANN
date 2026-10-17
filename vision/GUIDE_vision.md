# SAMPANN vision: step-by-step guide

Written for Aditya and the team. Follow it top to bottom the first time. Commands are run
from the `vision/` folder unless it says otherwise.

Status words: BUILT (code exists and is tested), DESIGN (agreed, not built), OPEN (not decided).
Anything tested only on made-up data is called SYNTHETIC.

## 0. What vision does

- Development (stage 1 and 2): before and after photos of the same plate teach and check the
  model. `measure_pairs.py` gives leftover fraction per class per plate. BUILT.
- Live use (stage 3 and 4): only after photos exist. `leftover_signal.py` gives, per photo and
  class, how much area is left, a coarse level (none / little / half / most) and each class's
  share of the leftovers. The brain multiplies the shares by the weighed bin kg. BUILT.
- Vision does not claim grams. A small weighed audit checks that the signal moves with real
  leftovers (`audit_check.py`). BUILT.

Classes (from `classes.yaml`): rice, flatbread, dal_legume, sabzi, curd, other, plus thali as
the scale reference. The 14-class list from the menu notes is OPEN for a later stage.

## 1. One-time laptop setup (Windows)

1. Install Python 3.10, 3.11 or 3.12 from python.org. Tick "Add python.exe to PATH".
2. Open PowerShell in the `vision` folder (Shift + right-click in the folder > Open PowerShell).
3. Make a virtual environment and turn it on:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   If PowerShell says running scripts is disabled, run this once and try again:
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
   (Or use Command Prompt instead of PowerShell, where `.venv\Scripts\activate` just works.)
4. Install and test:
   ```
   python -m pip install -r requirements.txt
   python -m pytest tests
   ```
   Always use `python -m pip`, not plain `pip`, so packages go into the venv you just turned on.
   The tests should end with "62 passed".
5. Put the trained weights in `weights/`. The current 6-class model (on Aditya's laptop) is
   called `sampann_seg_v1.pt` in this guide.

Every new terminal: `cd` into `vision` and run `.venv\Scripts\activate` again. You know it is on
when the prompt starts with `(.venv)`.

## 2. Stage 1: photo day (easy 90° photos)

### What to bring
- 4 phones (one per shooter), charged.
- A kitchen scale that reads grams, for the after plates.
- The audit sheet (printed or in Google Sheets), see 2.4.
- 5 empty steel thalis to weigh once at the start.

### 2.1 Consent and privacy
- Ask the mess manager for permission before the meal. Put up a short notice at the return
  counter: "Plates are being photographed for a food waste project. No faces are recorded."
- Photograph plates only. No faces, no ID cards. If a hand is in the frame, that is fine;
  if a face is, delete the photo.
- Ask each student before taking the before photo of their plate. If they say no, skip them.
- Keep the photos in the team's Drive only. Write this in the paper's ethics statement.

### 2.2 How to shoot
- Phone held flat, straight above the plate (90°), about 40-50 cm up.
- The whole thali rim must be inside the photo. The thali is the scale: if part of it is cut
  off, areas from that photo are not comparable with others.
- No flash. Stand so your shadow is not on the plate. Tilt slightly if the steel shines a white
  glare spot into the camera (glare gets detected as rice, see section 13).
- Before photo: right after the student has served themselves, before they eat.
- After photo: the same plate at the return counter, before anything is scraped off.
- If you miss the after photo of a plate, keep the before photo anyway (it still helps
  training), but write it down.

### 2.3 Names (very important)
Every photo must be named:
```
YYYY-MM-DD_meal_PLATE_before.jpg
YYYY-MM-DD_meal_PLATE_after.jpg
```
for example `2026-10-18_lunch_A017_before.jpg` and `2026-10-18_lunch_A017_after.jpg`.

- meal is exactly `breakfast`, `lunch` or `dinner` (small letters).
- PLATE starts with the shooter's letter (A, B, C or D) and a number: A001, A002, ... for
  shooter A, B001, ... for shooter B. That way two shooters never use the same plate id.
- Use only letters, numbers and `-` in PLATE. No spaces, no extra `_`.
- The scripts read the date and meal from the name, because WhatsApp removes the date stored
  in the photo. A photo with a wrong name is refused by `split_by_day.py`.

Easiest way: each shooter keeps a paper list (plate number, before taken, after taken,
weight) and renames the photos in the evening. There is no renaming script yet.

Do not send photos through WhatsApp as normal photos: it shrinks and recompresses them. Upload
to the shared Drive folder, or send as "Document" in WhatsApp.

### 2.4 Weighing (audit sheet)
At the start, weigh 5 empty thalis and write the average. That is `thali_g`.

For each after plate you weigh, put the whole plate on the scale and write one row:

| date | meal | photo_id | weight_g | thali_g |
|---|---|---|---|---|
| 2026-10-18 | lunch | 2026-10-18_lunch_A017_after | 535 | |

- photo_id is the after photo's name without `.jpg`.
- weight_g is the whole plate with the leftovers, in grams.
- Leave thali_g empty if it is a normal mess thali (the average is used). Fill it if the plate
  is a different kind.
- Weigh before anything is scraped off, and after the photo.
- Save as CSV: `audit_sheet.csv`.

You don't need to weigh every plate. A few meals a month is the plan. Aim for at least 20
plates before reading anything into the result.

### 2.5 Which days to hold out (decide now)
The test set must be whole days the model never trains on. Decide before training which days
are test and which are validation, and write them down. Suggestion: photograph on at least 5
different days. Then keep 1 day for test and 1 for validation, and train on the rest.

If you only have photos from one or two days at first, you can split by plate
(`--unit plate`, see 7.3) to get going. That is weaker: the same day's light and dishes are on
both sides. Use day splits for the paper.

## 3. Pre-labelling (the model draws first drafts)

```
python src/prelabel.py --weights weights/sampann_seg_v1.pt --photos D:\sampann\photos_day1 --out D:\sampann\drafts_day1
```

It writes:
- `drafts_day1/images_for_cvat/`: the photos turned upright and resized to 1600 px. Use
  these in CVAT, not the originals.
- `drafts_day1/cvat_import.zip`: the draft masks.

It prints how many masks it drafted and how many photos had nothing. The v1 model has no
thali class, so there are no thali drafts yet; you draw the thali by hand in CVAT (one polygon
around the rim, a few seconds per photo).

Old model class names (chapati, daal, dahi, miscellaneous) are mapped to the new names
automatically.

Keep the held-out test day's photos in a separate folder and pre-label them separately. They
need careful labels too, because they are the exam.

## 4. CVAT: correct the drafts

Menu names below are from CVAT as we know it. If a button has moved in your version, look for
the same words nearby.

### 4.1 Project (once)
1. Go to app.cvat.ai and make a free account (or use your college's CVAT).
2. Projects > + > Create a new project. Name: SAMPANN.
3. Add labels with exactly these names, small letters, underscore included:
   `rice`, `flatbread`, `dal_legume`, `sabzi`, `curd`, `other`, `thali`.
   Label type: Polygon (or Any). One typo (Rice, dal-legume, roti) and those masks are dropped
   on import or rejected by `check_labels.py`.
4. Add your three teammates to the project (Actions > or the Members/Invite area of the
   organization).

### 4.2 Task (each photo batch)
1. Inside the project: + > Create a new task. Name it like `day1_round1`.
2. Upload all the photos from `images_for_cvat/`.
3. Advanced configuration > Segment size: 50. CVAT makes one job per 50 photos, so you can give
   jobs to different people.
4. Submit and wait until it says the task is created.

### 4.3 Import the drafts
1. Open the task. Actions > Upload annotations.
2. Format: Ultralytics YOLO Segmentation (the version number after it can differ).
3. Choose `cvat_import.zip`. Confirm that it may replace the current annotations.
4. Open a job and check that masks appear on the photos.

If CVAT rejects the zip because it has no images, run prelabel again with `--images-in-zip`
into a new folder and upload that zip instead.

### 4.4 Correct (each person, their own job)
Open the job, go through every photo:
- Fix masks that spill over the edge of the food. Drag the points.
- Delete junk: shiny steel glare marked as rice, the thali's own compartment walls marked as
  food, shadows.
- Check the class of each mask. Change a wrong label (the most common mix-up is dal_legume vs
  sabzi gravy).
- Draw anything the model missed, especially small leftovers in after photos (for example a
  few lobia beans).
- Draw the thali: one polygon around the outer rim.
- If your CVAT has AI Tools (SAM), click on a food item to get a mask quickly, then fix it.
- Save often (Ctrl+S). When a job is done, set it to "completed" or "validation".

What goes in which class (for the 6-class model):

| class | includes |
|---|---|
| rice | plain, jeera, pulao, biryani, fried rice |
| flatbread | chapati, roti, paratha, naan, kulcha, puri, bhature, uttapam |
| dal_legume | all dals, rajma, chole, black chana, lobia, kadhi, sambhar |
| sabzi | all vegetable and paneer dishes, dry or gravy, koftas, soya, pav bhaji |
| curd | curd, raita, dahi bhalla |
| other | everything else that is food: salad, sweets, egg, poha/upma, bread, snacks |
| thali | the plate itself, one polygon around the rim |

Rules:
- Don't label inedible parts (banana peel, egg shell, onion skin): Aditya decided they are not
  waste.
- Draw what you see. If the same gravy covers dal and sabzi, split it where it looks like it
  changes; don't draw two overlapping masks.
- An empty after plate is fine: draw only the thali.
- The same dish must get the same label in the before and after photo of a plate.

### 4.5 Review
One person opens each finished job and checks about 1 photo in 10. If more than one in those
has a real mistake, send the job back.

### 4.6 Export
1. Task > Actions > Export task dataset.
2. Format: Ultralytics YOLO Segmentation. Tick "Save images".
3. Download, and rename it `mess_export_round1.zip` (round2, round3 next time).

## 5. Check the labels

Unzip the export into a folder and run:
```
python src/check_labels.py --data D:\sampann\mess_export_round1
```
It prints instances per class and stops with ERROR lines if something is broken. Fix those in
CVAT, export again, check again. It must end with OK.

A warning that the class order differs from classes.yaml is fine: CVAT orders labels its own
way, and `split_by_day.py` fixes the order by name.

## 6. Upload to Drive for training

In the Google account you'll use in Colab, make the folder `MyDrive/sampann_vision/` and put
in it:
- `sampann.zip`: a zip of the repo (must contain `vision/` and `classes.yaml`).
- `dataset.zip`: the web Roboflow export, same as before. Or skip it and use Roboflow download
  in the notebook. After the first run the notebook saves `web_clean.zip` and reuses it.
- `mess_export_round1.zip` (and round2, ...): the CVAT exports, not unzipped.

The names must match exactly. A zip called `dataset (1).zip` or `finallldataset.zip` won't be
found.

## 7. Train in Colab

1. Open `notebooks/train_seg_colab.ipynb` in Colab (File > Upload notebook).
2. Runtime > Change runtime type > T4 GPU.
3. Run the first cell. When Drive asks to connect, pick the Google account that has
   `sampann_vision` in its Drive. If you pick another Gmail, the files are "not found".
4. Section 2: set `USE_ROBOFLOW` (False if you uploaded dataset.zip).
5. Section 3 checks every mess export. Every one must print OK.
6. Section 4: fill in `TEST_DAYS` and `VAL_DAYS` with the days you chose in 2.5, for example
   `TEST_DAYS = ['2026-10-21']`. Don't change them after you have seen a score.
   With only one or two days of photos, set `UNIT = 'plate'` (see 2.5).
7. Section 5 has the settings: 80 epochs, 3 seeds, and the augmentation
   (left-right and up-down flips, ±10° rotation, colour and brightness changes, copy-paste of
   food masks). Leave them unless there's a reason.
8. Run the rest. It trains 6 models: web photos only, and web + mess photos, 3 seeds each.

Colab can disconnect. Every finished run is saved in `MyDrive/sampann_vision/runs_v2/`.
Just open the notebook again and run all: finished runs are skipped and a half-done run
continues from its last epoch.

Outputs on Drive:
- `split_report.json`, `split_manifest.csv`: which photos and days went where.
- `runs_v2/<setup>_seed<n>/test_metrics.json`: scores of each run.
- `eval_v2/eval_report.md`, `ablation.csv`, `per_class.csv`: the tables.
- `sampann_seg_v2.pt`: the web + mess model with the best validation score. Download it into
  `vision/weights/`.

## 8. Read the results honestly

- Use the `food_mask_mAP50_95` rows for the ablation. They average the food classes only. The
  plain `mask_mAP` rows include thali, which the web-only model never saw, so they would
  flatter web + mess.
- Report mean and range over the 3 seeds, not the best seed.
- Classes with few test examples (the report flags under 30, a rule of thumb) have
  unreliable scores. Say so in the paper rather than leaving them out.
- The final model is picked on validation days, never on test days.
- Test scores measure "is the food found and outlined". They don't measure leftover grams.
  That is what the audit check (section 10) is for.

To rebuild the tables on the laptop from the Drive folder:
```
python src/eval_report.py --runs D:\sampann\runs_v2 --out outputs\eval
```

## 9. Run the leftover signal

### 9.1 Build the normal serving table (once per camera setup)
`leftover_level` compares each class's leftover area with a normal serving. The normal serving
is the median area of that class in before photos. Measure the before/after pairs first:
```
python src/measure_pairs.py --weights weights/sampann_seg_v2.pt --photos-dir D:\sampann\pairs --out outputs\pairs
python src/make_reference.py --measurements outputs\pairs\plate_measurements.csv --pairs outputs\pairs\pairs_processed.csv --out config\serving_reference.csv
```
Low-confidence rows are left out, and classes with under 10 plates get a warning.

Because it's a buffet, portions vary a lot between students, so a "normal serving" is only a
rough yardstick. That's why the levels are coarse (4 steps).

The shipped `config/serving_reference.csv` is blank on purpose. Until you build it,
`leftover_level` is blank and the rest still works.

### 9.2 After photos to plate_signal.csv
```
python src/leftover_signal.py --weights weights/sampann_seg_v2.pt --photos D:\sampann\after_day3 --out outputs\signal
```
- Before photos in the folder are skipped.
- Photos named without `_after` (like `2026-10-25_lunch_C0001.jpg` from a fixed camera) work.
- Photos with other names are skipped, unless you give `--date 2026-10-25 --meal lunch` for the
  whole folder.
- Add `--append` to add a new day to the same files without repeating photos already done.
- Add `--overlays outputs\overlays` to save each photo with its masks drawn, to check by eye.

Outputs: `plate_signal.csv` (the brain reads this; columns in README.md) and
`photo_status.csv` (one row per photo). Check the `scale_ref` column: `image` means no thali
was found and that photo's areas depend on how it was framed.

## 10. Audit check (does the signal follow real leftovers?)

After the weighed meals have been run through `leftover_signal.py`:
```
python src/audit_check.py --audit D:\sampann\audit_sheet.csv --signal outputs\signal --thali-g 410 --out outputs\audit
```
(410 is only an example; use your measured average from 2.4.)

It reports:
- Spearman correlation between vision's total leftover area and the weighed leftover grams,
  with a 95% interval. Closer to 1 is better. The paper claim is "the signal ranks plates by
  waste", not grams.
- The same for leftover levels, once the reference table is built.
- A clean-plate table: how often the scale and vision agree that a plate is empty.
- Plates lighter than the thali weight (check the scale or thali_g).

With under 20 plates it says so; the interval is then too wide to conclude anything.

## 11. Active learning rounds and retraining

After the first model is trained, label the photos it struggles with first:
```
python src/select_for_labelling.py --weights weights/sampann_seg_v2.pt --photos D:\sampann\all_unlabelled --n 100 --exclude-days 2026-10-21 --exclude-list D:\sampann\split_manifest.csv --copy-to D:\sampann\round2
```
- `--exclude-days`: always list the test days, so they're never picked.
- `--exclude-list`: the `split_manifest.csv` from Drive, so labelled photos aren't picked again.
- `--max-per-meal 15` spreads the picks over meals.
- Clean empty plates go last.

Then repeat: prelabel `round2` (section 3) > CVAT (4) > export as `mess_export_round2.zip` >
check (5) > put it in Drive next to round1 > run the notebook. Keep the same test days. Use a
new `RUNS` folder name in section 5 (for example `runs_v3`) so old runs aren't skipped as done.

## 12. Stage 3: fixed camera at the return counter (DESIGN)

- Mount a phone or webcam straight down over the spot where plates are put down, at a fixed
  height. Mark the plate spot with tape so plates land in the same place.
- Use steady light: a lamp above, no window behind. Turn off auto-flash.
- Plates only in frame. Point it so faces can't be seen. Put up the notice from 2.1.
- Name or rename files `YYYY-MM-DD_meal_C0001.jpg` (C for camera).
- Rebuild `config/serving_reference.csv` with pairs taken from this camera (9.1), because the
  framing differs from hand-held photos.
- Run `leftover_signal.py --append` each day, and the audit (10) a few meals a month.
- The gram numbers for the paper should come from this setup, not from hand-held photos.

## 13. What can break (from what we've already hit)

**Labels and data**
- **Box-only exports.** If a dataset mixes boxes (5 numbers per line) with polygons,
  Ultralytics silently trains detection, not segmentation. The old training log showed this
  ("len(segments) = 2936, len(boxes) = 2956"). `check_labels.py` flags box lines as errors;
  `remap_labels.py` drops them from the web data. Always export with polygons/segmentation.
- **The old 7 classes.** The Roboflow set had chapati, daal, dahi, food-images,
  miscellaneous, rice, sabzi. `remap_labels.py` maps them to the 6 classes and drops
  food-images. Don't train on the raw Roboflow `data.yaml`.
- **Class names in CVAT.** Must be spelled exactly as in 4.1. The CVAT export may list them in
  a different order; that's handled by name.
- **Duplicates across splits.** The web set had 5,257 images that were only 457 distinct
  photos (augmented copies), spread over train and test. That inflated the old score.
  `dedupe_split.py` groups them, and `split_by_day.py` keeps whole days apart and drops exact
  copies of held-out photos from train.
- **Small test set.** A day or two of photos gives few examples per class. Scores will jump
  between seeds. That's why there are 3 seeds and the report shows the range.
- **Test photos used for decisions.** Don't tune settings or pick the model on test days.

**What the model gets wrong**
- **Steel glare as rice.** Bright reflections on the thali are white and grainy-looking.
  Delete them in CVAT; shoot so the glare is small.
- **Sabzi vs dal gravy.** Brown and yellow gravies look alike, and the label can flip between
  the before and after photo of the same plate. Overlapping masks go to the more confident one,
  so the same gravy isn't counted twice, but the class can still be wrong. More mess labels of
  both are the real fix.
- **Small leftovers missed.** For example lobia in an after photo. Draw them in CVAT; the
  active-learning step picks such photos.
- **No thali found.** Then the area is a fraction of the whole photo, and a photo taken from
  closer gives bigger areas. Look at `scale_ref`. The thali class fixes this once it's trained.
- **The web photos have unlabelled thalis.** The web set has plates in it but no thali labels,
  so web + mess training sees thalis that are "not thali" in the web part. If the thali scores
  stay low, train it on mess photos only (tell Claude; this is a small change).

**Colab and laptop**
- **Wrong Gmail in the Drive mount.** The notebook then can't find `sampann_vision`.
  Disconnect (Runtime > Disconnect and delete runtime) and mount again with the right account.
- **Zip names.** The web set must be `dataset.zip`, the CVAT exports `mess_export*.zip`, the
  code `sampann.zip`. Downloads often come as `dataset (1).zip`; rename them.
- **Colab disconnects or runs out of GPU time.** Run all again; finished runs are skipped. If
  the free GPU limit is reached, continue the next day.
- **Windows, pip goes to the wrong Python.** Use `python -m pip install ...`.
- **Windows, "running scripts is disabled".** See 1.3.
- **Streamlit.** Start it with `python -m streamlit run app.py` from the activated venv. The
  editor's Run button runs it as a normal Python file, which doesn't work for Streamlit.
- **Phone photos turned sideways.** Phones store rotation separately from the image.
  `prelabel.py` saves upright copies; always upload those to CVAT.

## 14. What to send Claude after each round

- `split_report.json` and `eval_v2/eval_report.md` from Drive.
- `check_labels.py` output for each export.
- `photo_status.csv`, `plate_signal.csv` and `audit_report.md` when the audit has run.
- Any error message, copied in full.
