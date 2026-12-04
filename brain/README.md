# brain

Learns from the mess registers (what was cooked, what was left in the pots, the plates
counted and the bin weighed) and plans: how much to cook tomorrow, and next month's menu.
The step-by-step guide is ../GUIDE.md.

```
clean_data.py      read the template CSVs, check and clean them -> outputs/<run>/clean/
convert_old.py     the old v1 files (register 12-16 Oct, menu 1-15 Oct) -> templates
convert_mess.py    mess campus export (monthly xlsx) -> data/campus/
waste_model.py     campus waste mode: plate waste and leftover kg per meal, no headcount needed
make_synthetic.py  SYNTHETIC six months in the template format, for testing only
features.py        feature tables (only past dates are used for "recent" features)
models.py          baselines, LightGBM, XGBoost, Random Forest, Ridge
backtest.py        rolling-origin backtests (train on months before, test on the next)
retrain.py         backtest, pick what ships (champion/challenger), fit, save -> models/<run>/
plan_day.py        kg to cook per dish for one meal, P50/P80/P90
bin_split.py       bin kg per dish: register only (NNLS) and vision assisted, side by side
flags.py           EWMA/CUSUM flags, high bin rate, inseparable dishes, taken-not-eaten
insights.py        runs bin_split + flags + SHAP -> outputs/<run>/
make_menu.py       next month's menu draft (PuLP), and saving the staff's approved version
feedback.py        staff quantity overrides and menu edits
paper_tables.py    tables and figures for the paper from saved outputs
run_all.py         retrain -> insights -> menu draft -> paper tables
utils.py           config, paths, kg parsing

v3 (simulator + menu engine):
synth_calendar.py  day-by-day calendar 1 Apr 2024 - 31 Dec 2026 (real Apr-Sep 2026, rest assumed)
synth_calibrate.py aggregate stats of the real export -> calibration/*.json (safe to publish)
synth_generate.py  SYNTHETIC generator v3: 13 halls x 3 meals, dishes, plates, photos, 5 seeds
synth_validate.py  calibrate on Apr-Jun, test on real Jul-Sep: checks, TSTR, classifier AUC
menu_engine.py     forecast -> Bayesian dish scores -> PuLP weekly/monthly menu -> cook kg per hall
menu_sim.py        engine vs historical vs random menus in the simulator; Oct-Nov loop replay
gemini_menu.py     same inputs to Gemini, both scored by the same checks (cached, offline-able)
lp_compat.py       PuLP 2.x / 4.x helpers
run_v3.py          rebuilds all of the above in one command
mappings/category_map.csv  caterer item -> menu category -> vision class
config.yaml        every setting; "guess" means not tuned yet
mappings/          dish_info.csv (dish -> category), dish_aliases.csv (other spellings)
data/real/         the mess's data in the template format
data/synthetic/    SYNTHETIC data, never mixed with real
data/v1_format/    the old transcribed register and menu
data/mess_raw/     the mess xlsx files, Apr-Sep 2026
data/campus/       converted campus data, corrections.csv, calendar.csv
```

`<run>` is the data folder's name, with SYNTHETIC_ in front for synthetic data.

## Setup and tests

```
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests            # 25 tests (test_app needs streamlit)
```

## Quick run

```
python run_all.py --data data/synthetic/SYNTHETIC_six_months
python plan_day.py --data data/synthetic/SYNTHETIC_six_months --date 2026-10-01 --meal lunch
```

## v3 quick run

```
python run_v3.py --quick           # one seed, ~8 minutes; drop --quick for all 5 seeds + scenarios
python menu_engine.py --data data/synthetic/SYNTHETIC_v3_seed7 --start 2026-11-30
python menu_engine.py --data data/synthetic/SYNTHETIC_v3_seed7 --month 2026-12
```

Generated v3 data is gitignored (about 13 MB a seed); the generator, the calibration JSONs and the
seeds in config.yaml rebuild it exactly.

## Status

BUILT and tested on SYNTHETIC data only. data/real has the 14 meals from 12-16 Oct, which have
no headcount and no cooked kg, so nothing can be trained on real data until the six months of
registers are converted. No result in this folder says anything about the real mess yet.
