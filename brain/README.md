# brain

Takes the plate waste the mess weighs each meal (from the waste register) and the leftover
areas from `vision/`, and estimates how many kg of that waste came from each dish. Then it
tracks dishes over time and suggests swaps or quantity changes.

Outputs:
- `dish_plate_waste.csv`: estimated plate waste kg per dish per meal
- `dish_flags.csv`: trend per dish (persistent / one-off / normal / insufficient) and a suggestion

## Setup

Python 3.10+.

```bash
cd brain
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests      # 9 tests
```

## Running

```bash
python demo.py                 # full run on generated plate data (SYNTHETIC)
python sample_size_check.py    # SYNTHETIC: split error vs plates per meal
```

`demo.py` writes two runs to `outputs/`:
- `A_real_register_SYNTHETIC_plates`: the 14 real register meals (12-16 Oct) with generated plates
- `B_SYNTHETIC_8_weeks`: 8 generated weeks with Ghiya kofta, Dal bukhara and Macaroni planted
  as high-waste dishes, to check the trends

With real files from `vision/`:

```bash
python run.py --register data/real/register.csv \
    --pairs ../vision/outputs/pairs_processed.csv \
    --plates ../vision/outputs/plate_measurements.csv \
    --out outputs/real_run
```

`outputs/vision_sample_SYNTHETIC` is the same command run on the output of
`vision/src/make_synthetic.py`.

## Six months of mess data (Apr-Sep 2026)

The mess's six months come from the mess waste website for the whole campus. They have no
plate photos, so the split above can't use them. They're used to see what a normal meal looks
like instead:

```bash
python mess_export.py     # data/mess_raw/*.xlsx -> data/campus/campus_register.csv
python normal_levels.py   # -> outputs/six_months/normal_levels.csv and register_check.csv
```

`register_check.csv` marks every meal in `data/real/register.csv` as low / normal / high against
Tejas's own levels (late August onwards). On photo day, check that the day was normal before
reading its split. The "Six months" tab in app.py shows all of it.

## Inputs

| File | Notes |
|---|---|
| `data/real/register.csv` | Transcribed waste register: `date, meal, record_type, items, kg, is_synthetic`. One `plate_waste` row per meal. The `kitchen_leftover` rows list every dish served (even "Nil" ones), and that list is what counts as served. Kitchen leftover kg is not used. |
| `pairs_processed.csv`, `plate_measurements.csv` | From `vision/`. Only `status = ok` pairs are used; `low_conf` rows are dropped. |
| `data/real/menu.csv` | Printed menu, 1-15 Oct. Gives each dish its class. |
| `data/real/special_meals.csv` | Special meals get split but are left out of trends. |
| `mappings/dish_aliases.csv` | Register spellings -> menu dishes, plus dishes not on the menu and drinks. Add a row when the run report lists an unmatched dish. |
| `mappings/dish_class_overrides.csv` | Fixes where the menu's class belongs to the alternative dish. |
| `config.yaml` | Class mapping, densities, trend thresholds, synthetic generator settings. The class list must match `../classes.yaml`. |

## How it works

**Split.** For each meal, `share(c) = sum of area_after(c) * density(c)` over the photographed
plates, divided by the same over all classes, and `kg(c) = plate_waste_kg * share(c)`. Each
class's kg goes to the dish served in that class. If several dishes share a class (with 6
classes, salad, fryums and dessert all end up in `other`) the kg is reported for the group,
e.g. `Fryums; Jalebi`, not split evenly. Drinks and soup get nothing since they aren't on
the thali.

**Trends.** Raw kg moves with headcount and we don't have attendance, so trends use the
dish's share instead. Share is multiplied by the number of classes in that meal (the waste
index, 1.0 = an equal part) because otherwise a 3-class breakfast looks worse than a
6-class lunch. An appearance is "above" when the index is more than `margin` over the
median for its class at that meal. `persistent` = above in at least `m_above` of the last
`last_n` appearances; `insufficient` = fewer than `min_appearances`.

**Suggestions.** A persistent dish gets a swap with another same-class dish from the menu at
that meal, preferring one with a lower waste index. Repeat items (chapati, curd, tea, milk)
only get a quantity note. A persistent group gets "needs finer vision classes".

Each run folder also has `served_dishes.csv` and a `run_report.md` with input checks
(unmatched dishes, meals that don't match the menu). SYNTHETIC runs also write
`SYNTHETIC_split_vs_truth.csv` and `SYNTHETIC_planted_detection.csv`.

Results so far are in [outputs/RESULTS_SYNTHETIC.md](outputs/RESULTS_SYNTHETIC.md). They are
all SYNTHETIC.

## Limitations

- Area share is treated as mass share (density 1.0 for every class).
- Assumes only thali leftovers go in the bin. Soup bowls or cups emptied into it would get
  spread over the thali classes. Not checked yet.
- Assumes the photographed plates are representative of all plates.
- Per-dish kg can't be validated on real data because the meal totals match by
  construction. That needs a few meals where dishes are weighed separately.
- No thali labels in `vision/` yet (`scale_ref = image`), so plates photographed from
  different distances get unequal weight.
- Trend thresholds are untuned.
