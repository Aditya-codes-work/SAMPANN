# SAMPANN: the complete guide (stages 1 to 4)

Written for Aditya and the team. Follow it top to bottom the first time. Each step says what
to type, what you should see, and what to do if you don't.

Status words: **BUILT** (code exists and has tests), **DESIGN** (agreed, not built yet),
**OPEN** (not decided), **UNVERIFIED** (built, but not yet checked on real data).
Anything made from generated data is **SYNTHETIC**, and every such file, folder and report
says so. Synthetic data only tests the code. It is never added to real data.

Contents
- Part A. Setup (section 1)
- Part B. Data: what to record and how to bring in six months of registers (sections 2-4)
- Part C. Brain: training, daily plan, monthly menu, insights, paper tables (sections 5-11)
- Part D. The app (section 12)
- Part E. The plan, stage 1 to stage 4 (section 13)
- Part F. What can break (section 14), what to send Claude (section 15)
- Part G. Vision, the full step-by-step (sections V0-V14, from vision/GUIDE_vision.md)

## 0. The loop SAMPANN runs

```
plan (monthly menu, daily kg)  ->  cook and serve  ->  measure  ->  learn  ->  plan again
                                                    registers      retrain brain
                                                    after photos   retrain vision
                                                    staff edits    (feedback)
```

Two kinds of waste, kept apart everywhere:
- **leftover**: cooked but never served, left in the pots. Comes from cooking too much, so the
  daily plan is what reduces it.
- **bin waste**: what students take and then scrape into the bin. Comes from dishes students
  don't like or portions that are too big, so the menu is what reduces it.

Peels and shells in the bin are ignored for now (Aditya's decision).

Folder layout:
```
SAMPANN/
  GUIDE.md  README.md  app.py  classes.yaml  requirements_app.txt
  templates/      empty CSVs with the right columns
  brain/          data/, mappings/, the scripts, outputs/, models/, feedback/, tests/
  vision/         src/, config/, notebooks/, weights/, tests/, GUIDE_vision.md
```

---------------------------------------------------------------------------------------------

# Part A. Setup

## 1. One-time laptop setup (Windows)

1. Install Python 3.10, 3.11 or 3.12 from python.org. On the first screen tick
   "Add python.exe to PATH". (The code was tested with Python 3.13 on Linux too.)
2. Unzip `SAMPANN_v2.zip` into your SAMPANN repo folder (see 1.1 for git).
3. Open PowerShell in the repo folder: Shift + right-click inside the folder > "Open PowerShell
   window here".
4. Make one virtual environment for the brain and the app, and turn it on:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   If PowerShell says "running scripts is disabled on this system", run this once, close and
   reopen PowerShell, and try again:
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
   Or use Command Prompt (cmd) instead, where `.venv\Scripts\activate` just works.
   You know the venv is on when the prompt starts with `(.venv)`.
5. Install:
   ```
   python -m pip install --upgrade pip
   python -m pip install -r requirements_app.txt
   ```
   Always `python -m pip`, never plain `pip`: plain pip can belong to another Python and the
   packages end up where the venv can't see them.
6. For the photo parts (vision scripts, and the app's After photos and Measure a plate tabs)
   also install vision's packages into the same venv. This downloads PyTorch, which is large:
   ```
   python -m pip install -r vision/requirements.txt
   ```
7. Run the tests:
   ```
   cd brain
   python -m pytest tests
   cd ..\vision
   python -m pytest tests
   cd ..
   ```
   You should see `25 passed` for brain and `62 passed` for vision. If streamlit isn't
   installed, brain shows `24 passed, 1 skipped`; that's fine.

Every new terminal: go to the repo folder and run `.venv\Scripts\activate` again.

Mac or Linux: the same, with `python3 -m venv .venv` and `source .venv/bin/activate`.

### 1.1 Putting it in git
```
git pull
git status                      # should be clean before you unzip
```
Unzip, then:
```
git add README.md GUIDE.md app.py classes.yaml requirements_app.txt templates brain vision .gitignore
git status                      # check: no .venv, no .pt, no .pkl files listed
git commit -m "SAMPANN v2: brain forecasts and menu, vision tools, app"
git push
```
The old `streamlit/app.py` from the v1 zip is replaced by `app.py` at the repo root.

---------------------------------------------------------------------------------------------

# Part B. Data

## 2. What the mess records, and the template for each

The brain reads three CSV files from one data folder (normally `brain/data/real/`). Empty
copies with the right header are in `templates/`. One row per line below.

### 2.1 meals.csv: one row per meal

| column | what | example (not real data) |
|---|---|---|
| date | the day, `2026-10-15` (15.10.26 and 15/10/2026 also work) | 2026-10-15 |
| meal | `breakfast`, `lunch` or `dinner` (dessert goes under dinner) | lunch |
| headcount | plates counted at that meal | 412 |
| bin_kg | weight of the plate-scrap bin for that meal, kg | 5.6 |
| special_day | blank on a normal day; otherwise one word, always spelled the same: `exam`, `holiday`, `festival`, `special meal`, `sports day` ... | exam |

Extra columns (trim_kg, sample_kg, note) are allowed and kept, but not used.

### 2.2 production.csv: one row per dish per meal

| column | what | example (not real data) |
|---|---|---|
| date | as above | 2026-10-15 |
| meal | as above | lunch |
| dish | dish name as written in the register | Kadhi pakoda |
| cooked_kg | how much of the dish was cooked, kg | 38 |
| leftover_kg | how much was never served (left in the pots), kg. `Nil` or 0 if none | 1.4 |
| leftover_group | only if the register gives one leftover figure for several dishes: the same short code (g1, g2) on each of those rows, and the group's total in leftover_kg on each row | g1 |
| note | anything worth remembering (optional) | reading uncertain |

Rules:
- Every dish served gets a row, including drinks, curd, salad, sweets. Condiments (pickle,
  chutney) can be left out if the mess doesn't weigh them.
- kg values can be typed as `3.1`, `3.1 kg`, `750 g` or `Nil`. Anything else is an error.
- Don't leave a dish out because its leftover was Nil: then it looks like it wasn't served.
- Grouped leftovers get split by each dish's cooked kg. If the mess always writes groups,
  per-dish leftover is a guess; say so in the paper.

### 2.3 menu.csv: what is planned

| column | what | example |
|---|---|---|
| date | the day | 2026-11-02 |
| meal | breakfast, lunch, dinner | lunch |
| dish | one dish per row | Rajma masala |

The daily plan reads tomorrow's dishes from here. The app's menu approval writes next month's
menu into this file. For the past months you don't need it (production.csv already says what
was served).

### 2.4 Files from vision (optional, same folder)
`plate_signal.csv` and `photo_status.csv`, written by `vision/src/leftover_signal.py` or by the
app's After photos tab. Columns are in `templates/` and in section V9. Don't edit them by hand.

### 2.5 The two mapping files (brain/mappings/)
- `dish_info.csv`: every dish once, with its `category` (rice, flatbread, bread_slice,
  dal_legume, sabzi, curd, grain_dish, egg_boiled, egg_cooked, fried_snack, sweet, salad,
  fruit, condiment, drink). `vision_class` can stay blank: it is filled from the category
  (config.yaml `category_to_vision`). Drinks get no vision class, so they never get bin waste.
  It was built from the 1-15 Oct menu and the old register (115 dishes).
- `dish_aliases.csv`: other spellings: `raw_name,dish,weekday,meal,why`. weekday and meal are
  usually blank; fill them only when the same word means different dishes on different days
  (the register writes "bhaji" for Pav bhaji on Monday lunch and for Aloo bhaji on Friday
  breakfast).

Check with the mess before merging names that may be the same dish: the 1-15 Oct menu has
"Steam rice", "Steamed rice" and "Plain rice" as three dishes. If they are the same rice,
add aliases so they become one dish, or the model learns three thin histories instead of one.

## 2.6 The mess campus export (Apr-Sep 2026, added 17 Oct)

The six months we got are not the Tejas register. They are the export from the mess waste
website for the whole campus: one row per weighing, mess categories instead of dish names,
no headcount and no cooked kg. So they don't go into meals.csv / production.csv. They have
their own converter and their own "campus waste" mode:

```
brain/data/mess_raw/    April.xlsx ... September.xlsx, exactly as downloaded
brain/data/campus/      corrections.csv and calendar.csv (you edit these), plus what the converter writes
cd brain
python convert_mess.py  -> data/campus/waste_meals.csv, waste_items.csv, issues.csv
python waste_model.py   -> outputs/campus/waste_report.md and the other outputs/campus/ files
```
Or press **Convert and retrain campus models** on the Campus waste tab.

- Dates in the export are month/day/year. The converter reads them that way.
- Apr-Jul rows mostly don't say the meal. Each day is typed as dinner, lunch, breakfast, each
  block ending with its "Consumer Plate Waste" row, so the meal comes from the position (only
  on days with exactly 3 blocks; the others go to issues.csv).
- corrections.csv fixes typos (22 Apr Veg Trimmings 238 -> 23.8, from Aditya).
- calendar.csv marks term / changeover / break / summer_sem. The dates were read off the plate
  waste curve; check them against the academic calendar.
- From late August each hall logs its own rows. Meal totals stay the same, but leftover per
  category isn't comparable across that change, so category flags only use the hall-wise data.
- New months: download them into mess_raw/ with the month name as the file name and run both
  scripts again.

## 3. Bringing in six months of registers (step by step)

We haven't seen the mess's six-month files yet, so this is written for any format. Do it for
one month first, check it, then do the rest.

### 3.1 Get the registers into a spreadsheet
- If the mess has Excel files: open one and look at how one meal is laid out.
- If they are paper registers: photograph each page flat, then type them into Google Sheets
  using the template columns. Two people: one reads, one types. Write `reading uncertain` in
  note when a number is hard to read; don't guess.
- If the layout is one row per meal with dishes across the columns, it is easier to fix the
  layout in the spreadsheet (one row per dish) than to write a converter.

### 3.2 Make the three CSVs
1. In Excel or Sheets, make three sheets with exactly the template headers.
2. Fill them. Use the same spelling of meal names every time.
3. File > Download/Save as > CSV (UTF-8). Save as `meals.csv`, `production.csv` and (if you
   have it) `menu.csv` into `brain/data/real/`.
   - The folder already has the 14 converted meals from 12-16 Oct. Replace them with your
     files (they have no headcount and cooked kg, so they can't train anything anyway), or
     keep them by pasting your rows below theirs.
4. If the mess file needs a converter script, copy `brain/convert_old.py` and change it: it is
   a worked example of turning the old register layout into the templates.

### 3.3 Check and clean
```
cd brain
python clean_data.py --data data/real
```
It prints counts and writes `outputs/real/clean/issues.csv`. Open issues.csv in Excel:
- **ERROR** rows must be fixed in your CSV (leftover more than cooked, a meal entered twice,
  negative numbers, no cooked kg at all).
- **WARN** rows: read each kind once.
  - `dish 'X' is not in mappings/dish_info.csv`: either a spelling (add a row to
    dish_aliases.csv) or a new dish (add a row to dish_info.csv with its category).
  - `too big, probably grams`: a number over 200 kg in a kg column. Fix it.
  - `served per head ... far from this dish's usual`: an outlier, kept out of training. Check
    the register: a typo, or a real odd day (then write the reason in special_day).
  - `headcount missing`: that meal can't be used for per-head numbers.
- **INFO**: days with no meals at all (holidays, or not entered). Check they are real holidays.

Run it again until there are no ERROR rows and every WARN is understood.
The cleaned tables are in `outputs/real/clean/` if you want to look at them.

### 3.4 How much data is enough
- retrain.py refuses to train with fewer than 200 usable dish rows or 60 meals with a
  headcount.
- The backtest needs at least 45 days before the first test month. With six months you get
  three test months.
- A dish served fewer than 3 times is pulled towards its category average.

## 4. What to keep recording from now on

Every meal, the same as the six months: headcount, bin kg, cooked kg and leftover kg per dish,
and special_day. Type them in the app's **Log actuals** tab (section 12) or straight into the
CSVs. The model gets better every month only if this continues.

---------------------------------------------------------------------------------------------

# Part C. Brain

All commands in Part C are run inside `brain/` with the venv on.

## 5. First run on SYNTHETIC data (proves your setup works)

```
python run_all.py --data data/synthetic/SYNTHETIC_six_months
```
Takes under a minute. It runs:
1. retrain.py: clean, backtest every model, pick the winners, train them, save.
2. insights.py: bin split both ways, flags, SHAP.
3. make_menu.py: a draft for the month after the data.
4. paper_tables.py: tables and figures.

Look at `outputs/SYNTHETIC_six_months/`: `retrain_report.md`, `insights_report.md`,
`menu_draft_2026-10.md`, `paper/`. Every file starts with or carries the SYNTHETIC label.

The synthetic data has things planted on purpose, so you can see the code finds them:
Ghiya kofta, Dal bukhara and Macaroni have a high bin rate, and Kadhai soya's demand drops 35%
in the last month. `SYNTHETIC_planted_check.csv` shows whether they were found. Six months of
synthetic data look like the real templates (same dishes, same weekly menu shape) but every
number in them is invented, so the scores mean nothing about the mess.

To make the synthetic data again: `python make_synthetic.py`.

## 6. Training on the real data

```
python retrain.py --data data/real
python insights.py --data data/real
```
(or `python run_all.py --data data/real`, which also makes the menu draft and paper tables).

### 6.1 What it trains
| part | what it predicts | inputs (features) |
|---|---|---|
| headcount model | plates per meal | meal, weekday, special_day, same meal last week, mean of last 7 and 28 days |
| demand model | served kg per head per dish (served = cooked - leftover) | dish, category, meal, weekday, special_day, how many dishes and how many of the same category are served alongside, the dish's last 3 servings, the category's last 14 days, how popular the other dishes in the meal are, days since last served, how often it ran out recently |
| range models | P50, P80, P90 of served kg per head | same |

Models compared: two simple baselines (the average by dish, meal and weekday; and "same as
last time"), LightGBM, XGBoost, Random Forest and Ridge regression. Settings are sensible
defaults, not tuned.

### 6.2 Backtest: how the score is made
Rolling origin, by month. With April to September:
```
train Apr-Jun  -> test Jul
train Apr-Jul  -> test Aug
train Apr-Aug  -> test Sep
```
The model never sees the month it is tested on. Inside a test month the "recent" features use
the real values of earlier days, which is exactly what the daily plan has (yesterday's
register is known when planning tomorrow). These are one-day-ahead scores.

### 6.3 Reading retrain_report.md
- **WAPE** = sum of |error| / sum of actual. 0.08 means the forecast was off by 8% of the
  total. Lower is better. It's in kg, so big dishes count more, which is what matters for food.
- **MAE**: average error per meal (headcount) or per dish (kg). mae_g_per_head is grams per
  student.
- **Shipped**: the model used for planning. Rules:
  - An ML model ships only if it beats the better baseline by at least `forecast.ship_margin`
    (0.005, half a percentage point of WAPE). If not, the baseline ships. That's a good
    result to report honestly, not a failure.
  - At the next retrain, a new winner replaces the current model (the champion) only if it is
    better by `retrain.min_gain` (0.01) on the same test months.
- **Ranges** table: coverage should be near the quantile (P80 near 0.80, P90 near 0.90).
  Higher means the ranges are wider than needed (safe, but more leftover). Lower means you
  will run short more often than you think. The ranges include the headcount uncertainty,
  estimated from "same meal last week" errors, so they lean wide.
- **Ran out**: the share of dish-meals with zero leftover. On those days students would have
  taken more if there had been more, so served kg is less than demand and the forecast leans
  low. If this share is high (over 20-30%), tell Claude: it changes how the model should
  be trained.

Write in the paper: mean ± sd of WAPE over the test months (paper/table2_demand.md has it).

### 6.4 What counts as cheating (data leakage), and how the code avoids it
- Using any information from the test month to train: backtest.py trains only on dates
  before the test month. tests/test_backtest.py checks this.
- "Recent" features that include the day being predicted: features.py only uses earlier
  dates. tests/test_features.py changes the future and checks the past features don't move.
- Choosing settings by looking at test scores: don't. If you tune anything, keep the last
  month out completely and say in the paper which months were used for what.
- Synthetic rows in real data: clean_data.py refuses a folder that mixes them.

## 7. Daily use: tomorrow's quantities

In the app: **Daily plan** tab. Or:
```
python plan_day.py --data data/real --date 2026-11-02 --meal lunch
python plan_day.py --data data/real --date 2026-11-02 --meal lunch --headcount 410 --level 0.9
```
- Dishes come from menu.csv for that date. `--dishes "Rajma masala; Plain rice; Chapati"`
  overrides that.
- Without `--headcount` the headcount model forecasts it. If the mess knows the number (for
  example from registrations), enter it; then the range only covers dish demand.
- `--level` picks the line to cook at: 0.5, 0.8 (default) or 0.9.
  - P50: half the days students take less, half more. Least leftover, runs short often.
  - P80: runs short about 1 day in 5 for that dish.
  - P90: runs short about 1 day in 10, more leftover.
  These are the targets; the backtest coverage says how close the real numbers are.
- Columns: served_p50/p80/p90_kg, cook_kg (at your level), expected_leftover_kg (cook_kg minus
  P50), expected_bin_kg (P50 × the dish's bin rate), note (new dish, few servings).
- A dish not in dish_info.csv gets the overall average and a note. Add it to dish_info.csv
  with its category, and next time it gets its category's average until it has history.
- If the staff cook a different amount, type it in the app's staff_kg column with a reason
  and press Save. That goes to `feedback/real/quantity_overrides.csv`. retrain.py later
  checks who was closer to what was served, the model or the staff. Overrides are not used as
  training targets (the model would learn the staff's habits, not the students' demand).

## 8. Monthly use: next month's menu

In the app: **Menu draft** tab > Make draft > edit > Approve. Or:
```
python make_menu.py --data data/real --month 2026-11
```
How the draft is made:
1. The menu shape is learnt from the last 90 days: for each meal and weekday, how many dishes
   of each category (for example lunch = 1 dal, 1 sabzi, 1 rice, 1 salad). Dishes served at
   80% or more of a meal's days (chapati, tea) are staples and always stay.
2. Each dish that has been served at that meal gets a score inside its category:
   `cost = z(waste per head) - 0.5 × z(served per head) + 0.5 × (times staff removed it)`,
   where waste per head = leftover per head + bin rate × served per head.
3. PuLP picks the dishes with the lowest total cost, with one rule: a dish is served at most
   once in any 5 days at the same meal. A category with fewer dishes than that (only 2 egg
   dishes for a daily egg slot) gets a shorter window; the .md report lists those.

The `menu_draft_<month>.md` report compares the draft's estimated waste per head with the
last month. That number comes from the same averages that picked the draft, so the draft
always looks better. It is not a result. Only serving it and measuring shows the real effect
(stage 4).

Staff edits: change dish names, add or delete rows in the app, add a reason, Approve. The
approved menu is written into `data/real/menu.csv` (replacing that month), and every change is
saved in `feedback/real/menu_edits.csv`. A dish staff keep removing gets a penalty next month.

New dishes are never suggested by the model (it has no history for them). To try one, add it
in the app during editing.

## 9. Waste insights

```
python insights.py --data data/real
```
### 9.1 Bin waste per dish, two ways (side by side)
- **Register only**: across all meals, `bin_kg = Σ rate(dish) × served_kg(dish)`, solved
  with non-negative least squares, gently pulled towards the overall rate. Gives
  `bin_rates.csv`: the share of each dish's served kg that ends up in the bin.
  - Dishes always served together (same days, same meals) can't be told apart. They are
    listed in `inseparable_group` and flagged `inseparable`. Vision can split them.
  - `low_data`: fewer than 5 meals.
- **Vision assisted**: bin kg × each vision class's share of the plate leftovers from that
  meal's after photos. Dishes in the same class (all of "other") are reported together, never
  split evenly.
- `bin_side_by_side.csv` has both for every meal with photos, `bin_agreement.csv` per class.
  On real data there's no true kg per dish, so this shows how much they agree, not which is
  right. To know which is right, weigh the scraps of each dish separately for a few meals
  (OPEN: not planned yet).

### 9.2 Flags (dish_flags.csv)
| flag | means |
|---|---|
| demand_down / demand_up | students took clearly less / more than the model expected, recently. EWMA and CUSUM charts on forecast errors, centred on the dish's own past error |
| leftover_up | more left in the pots than usual for that dish, recently |
| high_bin_rate | bin rate more than 1.5 × the median of its category |
| inseparable | always served together, register can't split their bin waste |
| taken_not_eaten | after photos show a lot left on plates (level 2-3), or leftovers on 60% of plates while levels aren't set up |

"Recently" = the last 30 days of data. Thresholds are in config.yaml `flags:` and are first
guesses. Expect a few false alarms among 100+ dishes; a flag is a reason to look, not proof.

### 9.3 SHAP
`shap_global.csv`: which features move the demand forecast most, in grams per head.
`shap_flagged.csv`: for each flagged dish, the three features that pushed its last forecast up
or down (dish name and category are left out because they only say "this is a dal").
SHAP values come from the LightGBM model, even when another model ships.

## 10. Retraining (monthly)

At the start of each month, after the last month's registers are in:
```
python run_all.py --data data/real
```
Then check `retrain_report.md`: which model shipped, and the note (kept, replaced, or no
longer beating the baseline). `models/real/registry.csv` keeps a line per retrain.
If the data changes a lot (new caterer, new menu style, the vacation months), read the flags
and the backtest before trusting the plan.

## 11. Paper tables and figures

```
python paper_tables.py --data data/real
```
Reads the saved outputs (no retraining) and writes `outputs/real/paper/`:
table1 headcount, table2 demand, table3 ranges, table4 bin split, table5 flags, table6 menu,
fig1 WAPE by month, fig2 range coverage, fig3 bin rates, fig4 register vs vision.
Mean ± sd over test months. Synthetic runs say SYNTHETIC in every title.

---------------------------------------------------------------------------------------------

# Part D. The app

From the repo root, venv on:
```
python -m streamlit run app.py
```
It opens in the browser. Don't use the editor's Run button (it runs app.py as plain Python).

Sidebar: pick the data folder (data/real or the SYNTHETIC one). Shows data issues and which
models are trained. **Retrain now** runs retrain + insights for that folder.

| tab | what |
|---|---|
| Campus waste | the mess export: next 7 days of plate waste and leftover kg (P50/P80/P90), per-day chart, leftover by category, halls, flags, backtests. Convert and retrain button. REAL data, campus totals |
| Daily plan | pick date, meal, level; optional headcount; Make plan; change staff_kg with a reason and Save (feedback) |
| Menu draft | Make draft for a month, edit the table, Approve (writes menu.csv, saves edits as feedback) |
| Waste insights | flags, SHAP, bin rates, register vs vision side by side, backtest report |
| After photos | upload after photos for a meal; runs vision's leftover_signal.py and adds the rows to the data folder's plate_signal.csv and photo_status.csv. Needs a .pt in vision/weights/ and the vision packages. Refuses the SYNTHETIC folder |
| Log actuals | type one meal's headcount, bin kg, special day and each dish's cooked and leftover kg. Saves into meals.csv and production.csv (replaces that meal if it was there). Refuses the SYNTHETIC folder |
| Measure a plate | the v1 before/after tab, unchanged |

The baseline tabs (register, per-dish, trends, split check) are gone here: this brain replaces them. They stay on main.

---------------------------------------------------------------------------------------------

# Part E. The plan, stage 1 to stage 4

## Stage 1: baseline (now)
Vision (team, section V2-V8): photo day with 90° before/after photos, pre-label, correct in
CVAT, check, train in Colab (web-only vs web + mess, 3 seeds), read the scores.
Brain (Aditya): convert the six months (section 3), clean until no ERRORs, run
`run_all.py --data data/real`.
**Done when**: vision has per-class scores on held-out days; the brain has a backtest table
for headcount and demand, and you know whether an ML model beats the baselines.

## Stage 2: the brain plans, vision measures
- Use the daily plan for real. Start by showing it next to what the cook planned, without
  changing anything, for 2 weeks. Log actuals every meal.
- Build vision's serving reference (V9.1) so leftover_level works; add the thali class.
- Start the after-photo signal on a few meals a week; the side-by-side bin split fills up.
**Done when**: two weeks of plans vs actuals logged, and coverage of P80 checked on those weeks.

## Stage 3: monthly menu and feedback
- Make the first menu draft, staff edit and approve it. Their edits go to feedback.
- Fixed camera at the return counter (V12), after photos every meal.
- Monthly retrain (section 10).
**Done when**: one month served from an approved SAMPANN draft, with all registers logged.

## Stage 4: pilot and running it
- Pilot: serve the SAMPANN menu and quantities for a month and compare waste per head
  (leftover and bin, separately) with the earlier months.
  - Honest problem: months differ (season, exams, headcount), so a before/after comparison
    is weak. IDEA: alternate weeks, SAMPANN quantities one week and the cook's own the next,
    for the whole month, and compare the weeks. Decide with the mess.
- Running it: retrain monthly, read the flags weekly, watch for drift when the menu style,
  the caterer or the season changes. A college server can run `run_all.py` on a schedule
  (DESIGN, not built).

Status today:
| part | status |
|---|---|
| templates, cleaning, converter | BUILT |
| baselines, LightGBM/XGBoost/RF/Ridge, rolling backtests, champion/challenger | BUILT, UNVERIFIED on real data |
| daily plan with P50/P80/P90 | BUILT, UNVERIFIED |
| bin split register-only and vision-assisted, side by side | BUILT, UNVERIFIED |
| EWMA/CUSUM flags, SHAP | BUILT, thresholds untuned |
| menu generator with repeat limit, staff edits as feedback | BUILT, UNVERIFIED |
| app tabs | BUILT (checked with Streamlit's test runner, not by a person clicking) |
| scheduled retraining on a server | DESIGN |
| weighing dishes' scraps separately to check the bin split | OPEN |
| pilot design (before/after vs alternating weeks) | OPEN |

---------------------------------------------------------------------------------------------

# Part F. What can break

## 14. Brain and data
- **Dish names drift.** "Kadhi pakoda", "Punjabi kadhi pakoda", "kadi pakora" become three
  dishes with thin histories. Fix with dish_aliases.csv after every import (clean_data.py
  warns about each unknown name).
- **Same word, different dish.** "bhaji" is Pav bhaji on Monday lunch and Aloo bhaji on Friday
  breakfast. Use the weekday and meal columns in dish_aliases.csv.
- **Missing days.** Holidays are fine (they show as INFO). Days the register wasn't filled
  look the same; ask the mess. Missing headcount means that meal can't be used per head.
- **Units.** A number typed in grams in a kg column (450 instead of 0.45) becomes blank with a
  warning if it's over 200; smaller mistakes (45 instead of 4.5) show up as outliers.
- **Grouped leftovers.** If the register gives one leftover figure for several dishes, the
  per-dish leftover is split by cooked kg, which is a guess.
- **Ran out (leftover 0).** Served is then less than demand. See 6.3.
- **Six months is not a year.** The model has never seen the months outside your data.
  Vacation months with a very low headcount can make the next normal month look odd; the
  "last week" and "last 28 days" features adapt within a couple of weeks. Seasonal dishes
  (summer drinks, winter sweets) are only learnt for the months you have.
- **New dishes** have no history: they get the category average (after you add them to
  dish_info.csv), and a "new dish" note in the plan.
- **Co-served dishes.** Dishes always served together can't be separated by the register-only
  bin split (flag `inseparable`). The demand model also can't tell whether low demand is the
  dish or its partner. Vision and menu variety both help.
- **Data leakage in backtests.** See 6.4. Never put the test month's data into training,
  never tune on test months, never mix synthetic rows into real data.
- **The menu draft looks better than last month.** Always, by construction. Not a result.
- **The ML model doesn't beat the baseline.** Possible with six months. Then the baseline
  ships and the paper says so; that's a valid finding.
- **PuLP solver.** PuLP 2.x includes the CBC solver. PuLP 3 and later don't, which is why
  requirements pin `pulp<3`. If make_menu.py says "greedy (LP: ...)", the solver failed or
  the rules couldn't be met; the greedy fallback still makes a draft.
- **Two apps open on the same files.** The app writes CSVs directly. Don't edit
  meals.csv in Excel while the app is saving; Excel also locks the file on Windows.
- **Excel changes dates and numbers.** Opening a CSV in Excel and saving can turn dates
  into 15-10-2026 or drop leading zeros. clean_data.py reads 15.10.26, 15/10/2026 and
  2026-10-15. If it can't read a date it says which.
- **Windows setup**: use `python -m pip` and `python -m streamlit run app.py`; activate the
  venv in every new terminal; see section 1 for "running scripts is disabled".
- **Long paths on Windows**: keep the repo near the top of a drive (D:\SAMPANN), because
  PyTorch installs can fail with very long paths.

Vision's own list (labels, glare, gravies, thali, Colab) is in section V13.

## 15. What to send Claude
- `outputs/real/clean/issues.csv` after the first import (or its summary line).
- `retrain_report.md` and `insights_report.md` after a run.
- The first 5 lines of each of your raw register files, if a converter is needed.
- Any error message, copied in full, with the command you ran.
- For vision, see V14.

---------------------------------------------------------------------------------------------

# Part G. Vision (from vision/GUIDE_vision.md)

Commands in this part are run from the `vision/` folder with the venv on. If you followed
section 1 you already have vision's packages; the venv in V1 can be the same one.

Inside Part G, numbers in brackets like (4) or (10) mean sections V4 and V10, and "notebook section" means a section of the Colab notebook.

## V0. What vision does

- Development (stage 1 and 2): before and after photos of the same plate teach and check the
  model. `measure_pairs.py` gives leftover fraction per class per plate. BUILT.
- Live use (stage 3 and 4): only after photos exist. `leftover_signal.py` gives, per photo and
  class, how much area is left, a coarse level (none / little / half / most) and each class's
  share of the leftovers. The brain multiplies the shares by the weighed bin kg. BUILT.
- Vision does not claim grams. A small weighed audit checks that the signal moves with real
  leftovers (`audit_check.py`). BUILT.

Classes (from `classes.yaml`): rice, flatbread, dal_legume, sabzi, curd, other, plus thali as
the scale reference. The 14-class list from the menu notes is OPEN for a later stage.

## V1. One-time laptop setup (Windows)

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

## V2. Stage 1: photo day (easy 90° photos)

### What to bring
- 4 phones (one per shooter), charged.
- A kitchen scale that reads grams, for the after plates.
- The audit sheet (printed or in Google Sheets), see V2.4.
- 5 empty steel thalis to weigh once at the start.

### V2.1 Consent and privacy
- Ask the mess manager for permission before the meal. Put up a short notice at the return
  counter: "Plates are being photographed for a food waste project. No faces are recorded."
- Photograph plates only. No faces, no ID cards. If a hand is in the frame, that is fine;
  if a face is, delete the photo.
- Ask each student before taking the before photo of their plate. If they say no, skip them.
- Keep the photos in the team's Drive only. Write this in the paper's ethics statement.

### V2.2 How to shoot
- Phone held flat, straight above the plate (90°), about 40-50 cm up.
- The whole thali rim must be inside the photo. The thali is the scale: if part of it is cut
  off, areas from that photo are not comparable with others.
- No flash. Stand so your shadow is not on the plate. Tilt slightly if the steel shines a white
  glare spot into the camera (glare gets detected as rice, see section V13).
- Before photo: right after the student has served themselves, before they eat.
- After photo: the same plate at the return counter, before anything is scraped off.
- If you miss the after photo of a plate, keep the before photo anyway (it still helps
  training), but write it down.

### V2.3 Names (very important)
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

### V2.4 Weighing (audit sheet)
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

### V2.5 Which days to hold out (decide now)
The test set must be whole days the model never trains on. Decide before training which days
are test and which are validation, and write them down. Suggestion: photograph on at least 5
different days. Then keep 1 day for test and 1 for validation, and train on the rest.

If you only have photos from one or two days at first, you can split by plate
(`--unit plate`, see V7 step 6) to get going. That is weaker: the same day's light and dishes are on
both sides. Use day splits for the paper.

## V3. Pre-labelling (the model draws first drafts)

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

## V4. CVAT: correct the drafts

Menu names below are from CVAT as we know it. If a button has moved in your version, look for
the same words nearby.

### V4.1 Project (once)
1. Go to app.cvat.ai and make a free account (or use your college's CVAT).
2. Projects > + > Create a new project. Name: SAMPANN.
3. Add labels with exactly these names, small letters, underscore included:
   `rice`, `flatbread`, `dal_legume`, `sabzi`, `curd`, `other`, `thali`.
   Label type: Polygon (or Any). One typo (Rice, dal-legume, roti) and those masks are dropped
   on import or rejected by `check_labels.py`.
4. Add your three teammates to the project (Actions > or the Members/Invite area of the
   organization).

### V4.2 Task (each photo batch)
1. Inside the project: + > Create a new task. Name it like `day1_round1`.
2. Upload all the photos from `images_for_cvat/`.
3. Advanced configuration > Segment size: 50. CVAT makes one job per 50 photos, so you can give
   jobs to different people.
4. Submit and wait until it says the task is created.

### V4.3 Import the drafts
1. Open the task. Actions > Upload annotations.
2. Format: Ultralytics YOLO Segmentation (the version number after it can differ).
3. Choose `cvat_import.zip`. Confirm that it may replace the current annotations.
4. Open a job and check that masks appear on the photos.

If CVAT rejects the zip because it has no images, run prelabel again with `--images-in-zip`
into a new folder and upload that zip instead.

### V4.4 Correct (each person, their own job)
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

### V4.5 Review
One person opens each finished job and checks about 1 photo in 10. If more than one in those
has a real mistake, send the job back.

### V4.6 Export
1. Task > Actions > Export task dataset.
2. Format: Ultralytics YOLO Segmentation. Tick "Save images".
3. Download, and rename it `mess_export_round1.zip` (round2, round3 next time).

## V5. Check the labels

Unzip the export into a folder and run:
```
python src/check_labels.py --data D:\sampann\mess_export_round1
```
It prints instances per class and stops with ERROR lines if something is broken. Fix those in
CVAT, export again, check again. It must end with OK.

A warning that the class order differs from classes.yaml is fine: CVAT orders labels its own
way, and `split_by_day.py` fixes the order by name.

## V6. Upload to Drive for training

In the Google account you'll use in Colab, make the folder `MyDrive/sampann_vision/` and put
in it:
- `sampann.zip`: a zip of the repo (must contain `vision/` and `classes.yaml`).
- `dataset.zip`: the web Roboflow export, same as before. Or skip it and use Roboflow download
  in the notebook. After the first run the notebook saves `web_clean.zip` and reuses it.
- `mess_export_round1.zip` (and round2, ...): the CVAT exports, not unzipped.

The names must match exactly. A zip called `dataset (1).zip` or `finallldataset.zip` won't be
found.

## V7. Train in Colab

1. Open `notebooks/train_seg_colab.ipynb` in Colab (File > Upload notebook).
2. Runtime > Change runtime type > T4 GPU.
3. Run the first cell. When Drive asks to connect, pick the Google account that has
   `sampann_vision` in its Drive. If you pick another Gmail, the files are "not found".
4. Notebook section 2: set `USE_ROBOFLOW` (False if you uploaded dataset.zip).
5. Notebook section 3 checks every mess export. Every one must print OK.
6. Notebook section 4: fill in `TEST_DAYS` and `VAL_DAYS` with the days you chose in V2.5, for example
   `TEST_DAYS = ['2026-10-21']`. Don't change them after you have seen a score.
   With only one or two days of photos, set `UNIT = 'plate'` (see V2.5).
7. Notebook section 5 has the settings: 80 epochs, 3 seeds, and the augmentation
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

## V8. Read the results honestly

- Use the `food_mask_mAP50_95` rows for the ablation. They average the food classes only. The
  plain `mask_mAP` rows include thali, which the web-only model never saw, so they would
  flatter web + mess.
- Report mean and range over the 3 seeds, not the best seed.
- Classes with few test examples (the report flags under 30, a rule of thumb) have
  unreliable scores. Say so in the paper rather than leaving them out.
- The final model is picked on validation days, never on test days.
- Test scores measure "is the food found and outlined". They don't measure leftover grams.
  That is what the audit check (section V10) is for.

To rebuild the tables on the laptop from the Drive folder:
```
python src/eval_report.py --runs D:\sampann\runs_v2 --out outputs\eval
```

## V9. Run the leftover signal

### V9.1 Build the normal serving table (once per camera setup)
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

### V9.2 After photos to plate_signal.csv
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

## V10. Audit check (does the signal follow real leftovers?)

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

## V11. Active learning rounds and retraining

After the first model is trained, label the photos it struggles with first:
```
python src/select_for_labelling.py --weights weights/sampann_seg_v2.pt --photos D:\sampann\all_unlabelled --n 100 --exclude-days 2026-10-21 --exclude-list D:\sampann\split_manifest.csv --copy-to D:\sampann\round2
```
- `--exclude-days`: always list the test days, so they're never picked.
- `--exclude-list`: the `split_manifest.csv` from Drive, so labelled photos aren't picked again.
- `--max-per-meal 15` spreads the picks over meals.
- Clean empty plates go last.

Then repeat: prelabel `round2` (section V3) > CVAT (4) > export as `mess_export_round2.zip` >
check (5) > put it in Drive next to round1 > run the notebook. Keep the same test days. Use a
new `RUNS` folder name in notebook section 5 (for example `runs_v3`) so old runs aren't skipped as done.

## V12. Stage 3: fixed camera at the return counter (DESIGN)

- Mount a phone or webcam straight down over the spot where plates are put down, at a fixed
  height. Mark the plate spot with tape so plates land in the same place.
- Use steady light: a lamp above, no window behind. Turn off auto-flash.
- Plates only in frame. Point it so faces can't be seen. Put up the notice from 2.1.
- Name or rename files `YYYY-MM-DD_meal_C0001.jpg` (C for camera).
- Rebuild `config/serving_reference.csv` with pairs taken from this camera (9.1), because the
  framing differs from hand-held photos.
- Run `leftover_signal.py --append` each day, and the audit (10) a few meals a month.
- The gram numbers for the paper should come from this setup, not from hand-held photos.

## V13. What can break (from what we've already hit)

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
- **Windows, "running scripts is disabled".** See V1 step 3.
- **Streamlit.** Start it with `python -m streamlit run app.py` from the activated venv. The
  editor's Run button runs it as a normal Python file, which doesn't work for Streamlit.
- **Phone photos turned sideways.** Phones store rotation separately from the image.
  `prelabel.py` saves upright copies; always upload those to CVAT.

## V14. What to send Claude after each round

- `split_report.json` and `eval_v2/eval_report.md` from Drive.
- `check_labels.py` output for each export.
- `photo_status.csv`, `plate_signal.csv` and `audit_report.md` when the audit has run.
- Any error message, copied in full.
