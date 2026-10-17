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

## Status

BUILT and tested on SYNTHETIC data only. data/real has the 14 meals from 12-16 Oct, which have
no headcount and no cooked kg, so nothing can be trained on real data until the six months of
registers are converted. No result in this folder says anything about the real mess yet.
