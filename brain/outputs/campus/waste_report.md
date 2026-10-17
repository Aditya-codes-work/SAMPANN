# Campus waste report (20261018_0410)

REAL data: mess campus export, 2026-04-01 to 2026-09-30, 507 meals.
All kg are campus totals (all halls). No headcount and no cooked kg, so nothing here is per head and
there is no cooking plan. Test months (each trained only on the months before it): 2026-07, 2026-08, 2026-09.

## Meals per part of the year (calendar.csv)
| term       |   count |   mean |
|:-----------|--------:|-------:|
| break      |      36 |    4.3 |
| changeover |      15 |   37.5 |
| summer_sem |     126 |   13.5 |
| term       |     330 |   67   |

## Backtests, mean WAPE over the test months (lower is better)
| target         | model           |   wape |   mae_kg |
|:---------------|:----------------|-------:|---------:|
| leftover_kg    | baseline_mean   | 0.2306 |   5.3184 |
| leftover_kg    | baseline_recent | 0.2968 |   6.7145 |
| leftover_kg    | lightgbm        | 0.2742 |   6.3578 |
| leftover_kg    | random_forest   | 0.2596 |   5.893  |
| leftover_kg    | ridge           | 0.2408 |   5.4152 |
| leftover_kg    | xgboost         | 0.2532 |   5.7546 |
| plate_waste_kg | baseline_mean   | 0.1376 |   6.6597 |
| plate_waste_kg | baseline_recent | 0.2395 |   9.6208 |
| plate_waste_kg | lightgbm        | 0.1357 |   6.1787 |
| plate_waste_kg | random_forest   | 0.1209 |   5.3559 |
| plate_waste_kg | ridge           | 0.1215 |   5.2564 |
| plate_waste_kg | xgboost         | 0.1197 |   5.4948 |

Per test month:
| target         | model           |   2026-07 |   2026-08 |   2026-09 |
|:---------------|:----------------|----------:|----------:|----------:|
| leftover_kg    | baseline_mean   |     0.336 |     0.202 |     0.154 |
| leftover_kg    | baseline_recent |     0.455 |     0.26  |     0.175 |
| leftover_kg    | lightgbm        |     0.394 |     0.257 |     0.172 |
| leftover_kg    | random_forest   |     0.395 |     0.234 |     0.149 |
| leftover_kg    | ridge           |     0.375 |     0.198 |     0.149 |
| leftover_kg    | xgboost         |     0.384 |     0.231 |     0.145 |
| plate_waste_kg | baseline_mean   |     0.189 |     0.124 |     0.1   |
| plate_waste_kg | baseline_recent |     0.457 |     0.159 |     0.103 |
| plate_waste_kg | lightgbm        |     0.211 |     0.116 |     0.08  |
| plate_waste_kg | random_forest   |     0.198 |     0.096 |     0.069 |
| plate_waste_kg | ridge           |     0.208 |     0.084 |     0.073 |
| plate_waste_kg | xgboost         |     0.184 |     0.098 |     0.078 |

Term days only (the full mess):
| target         | model           |   wape_term_days |   n |
|:---------------|:----------------|-----------------:|----:|
| leftover_kg    | baseline_mean   |           0.1834 | 192 |
| leftover_kg    | baseline_recent |           0.249  | 192 |
| leftover_kg    | lightgbm        |           0.2342 | 192 |
| leftover_kg    | random_forest   |           0.2141 | 192 |
| leftover_kg    | ridge           |           0.1883 | 192 |
| leftover_kg    | xgboost         |           0.2076 | 192 |
| plate_waste_kg | baseline_mean   |           0.1117 | 192 |
| plate_waste_kg | baseline_recent |           0.1621 | 192 |
| plate_waste_kg | lightgbm        |           0.0999 | 192 |
| plate_waste_kg | random_forest   |           0.0828 | 192 |
| plate_waste_kg | ridge           |           0.0782 | 192 |
| plate_waste_kg | xgboost         |           0.0879 | 192 |

Shipped: plate waste **xgboost** (WAPE 0.1197),
leftover **baseline_mean** (WAPE 0.2306).
An ML model ships only if it beats the best baseline by the ship margin in config.yaml.

## What moves the forecast (SHAP, LightGBM, kg)
| target         | feature     |   mean_abs_effect_kg |
|:---------------|:------------|---------------------:|
| plate_waste_kg | last        |                18.77 |
| plate_waste_kg | special_day |                 6.48 |
| plate_waste_kg | meal        |                 2.56 |
| plate_waste_kg | roll28      |                 1.61 |
| plate_waste_kg | roll7       |                 1.08 |
| plate_waste_kg | lag7        |                 0.98 |
| plate_waste_kg | weekday     |                 0.92 |
| leftover_kg    | roll7       |                 7.42 |
| leftover_kg    | special_day |                 3.32 |
| leftover_kg    | meal        |                 2.4  |
| leftover_kg    | last        |                 1.97 |
| leftover_kg    | roll28      |                 1.23 |
| leftover_kg    | lag7        |                 0.94 |
| leftover_kg    | weekday     |                 0.52 |

## Cooked leftover by category, term days
| item                    |   meals_logged |   total_kg |   mean_kg_when_logged |   share_of_leftover |   logged_in_share_of_meals |
|:------------------------|---------------:|-----------:|----------------------:|--------------------:|---------------------------:|
| Sambhar/Various Daal    |            234 |    2272.5  |                 9.712 |               0.224 |                      0.709 |
| Veg - Cooked w Gravy    |            208 |    1800.1  |                 8.654 |               0.177 |                      0.63  |
| Rice                    |            211 |    1424.2  |                 6.75  |               0.14  |                      0.639 |
| Veg - Cooked Dry        |            186 |    1294.97 |                 6.962 |               0.127 |                      0.564 |
| Chapati/Phulka          |            194 |     640    |                 3.299 |               0.063 |                      0.588 |
| Eggs - Dry              |            107 |     595.6  |                 5.566 |               0.059 |                      0.324 |
| Local Desserts          |             97 |     338.91 |                 3.494 |               0.033 |                      0.294 |
| Chana                   |             49 |     250.1  |                 5.104 |               0.025 |                      0.148 |
| Stuffed Paratha         |             53 |     199.2  |                 3.758 |               0.02  |                      0.161 |
| Parantha Stuffings Veg  |             56 |     176.15 |                 3.146 |               0.017 |                      0.17  |
| Noodles / Pasta - Plain |             40 |     159.6  |                 3.99  |               0.016 |                      0.121 |
| Tea                     |             57 |     135.2  |                 2.372 |               0.013 |                      0.173 |

Apr to late Aug is one campus row per category; after that each hall logs its own, with more
categories per meal. Meal totals stayed the same (about 31 kg either way) but the split between
categories shifted, so read the shares as rough.
meals_logged counts meals where the category had a leftover row. A category with nothing left (or
not on the menu) has no row, so we can't tell those apart without the menu.

## Leftover flags (last 30 days)
No flags yet. They only use the hall-wise logging that started in late August, and need a few weeks of it before the last 30 days. Expect them once October's data is in.

## Halls (only from late August)
| hall          |   mean_leftover_kg_per_meal |   total_kg |   meals_logged | first_date   |
|:--------------|----------------------------:|-----------:|---------------:|:-------------|
| Anantam Hall  |                        3.98 |     370.6  |            104 | 2026-08-27   |
| Neeram Hall   |                        3.29 |     299.8  |            103 | 2026-08-27   |
| Vyom Hall     |                        3.22 |     277    |            104 | 2026-08-27   |
| Avni Hall     |                        3.01 |     310.4  |            104 | 2026-08-27   |
| Amritam Hall  |                        2.91 |     261.5  |            103 | 2026-08-27   |
| Ananta Hall   |                        2.68 |     243.5  |            103 | 2026-08-27   |
| Agira Hall    |                        2.66 |     249.8  |            104 | 2026-08-27   |
| Tejas Hall    |                        2.61 |     185    |             72 | 2026-08-27   |
| Dhriti Hall   |                        2.56 |     260.95 |            104 | 2026-08-27   |
| Prithvi Hall  |                        2.52 |     216.8  |            104 | 2026-08-27   |
| Hostel-FRF&G  |                        2.35 |     192.7  |             83 | 2026-08-27   |
| New Tower E&F |                        2.2  |     158.5  |             72 | 2026-08-27   |
| Vahni Hall    |                        2.09 |     207.1  |            104 | 2026-08-27   |

## Next 7 days
| target         | date       | weekday   | meal      |   p50 |   p80 |   p90 |
|:---------------|:-----------|:----------|:----------|------:|------:|------:|
| plate_waste_kg | 2026-10-01 | Thursday  | breakfast |  55.9 |  67.5 |  71.6 |
| plate_waste_kg | 2026-10-01 | Thursday  | dinner    |  82   |  90.2 |  95.5 |
| plate_waste_kg | 2026-10-01 | Thursday  | lunch     |  73.1 |  89.6 |  97.7 |
| plate_waste_kg | 2026-10-02 | Friday    | breakfast |  54   |  65.3 |  69.2 |
| plate_waste_kg | 2026-10-02 | Friday    | dinner    |  82.9 |  91.2 |  96.6 |
| plate_waste_kg | 2026-10-02 | Friday    | lunch     |  74.7 |  91.5 |  99.9 |
| plate_waste_kg | 2026-10-03 | Saturday  | breakfast |  53.3 |  64.4 |  68.3 |
| plate_waste_kg | 2026-10-03 | Saturday  | dinner    |  80.4 |  88.4 |  93.7 |
| plate_waste_kg | 2026-10-03 | Saturday  | lunch     |  72.6 |  88.9 |  97.1 |
| plate_waste_kg | 2026-10-04 | Sunday    | breakfast |  53.3 |  64.5 |  68.3 |
| plate_waste_kg | 2026-10-04 | Sunday    | dinner    |  79.1 |  87   |  92.2 |
| plate_waste_kg | 2026-10-04 | Sunday    | lunch     |  75.9 |  93.1 | 101.6 |
| plate_waste_kg | 2026-10-05 | Monday    | breakfast |  58.6 |  70.9 |  75.1 |
| plate_waste_kg | 2026-10-05 | Monday    | dinner    |  81.9 |  90.1 |  95.4 |
| plate_waste_kg | 2026-10-05 | Monday    | lunch     |  79.5 |  97.4 | 106.3 |
| plate_waste_kg | 2026-10-06 | Tuesday   | breakfast |  56.6 |  68.3 |  72.5 |
| plate_waste_kg | 2026-10-06 | Tuesday   | dinner    |  81.8 |  90   |  95.4 |
| plate_waste_kg | 2026-10-06 | Tuesday   | lunch     |  77   |  94.3 | 103   |
| plate_waste_kg | 2026-10-07 | Wednesday | breakfast |  57.2 |  69.1 |  73.2 |
| plate_waste_kg | 2026-10-07 | Wednesday | dinner    |  84.2 |  92.7 |  98.1 |
| plate_waste_kg | 2026-10-07 | Wednesday | lunch     |  75.5 |  92.5 | 100.9 |
| leftover_kg    | 2026-10-01 | Thursday  | breakfast |  16.7 |  25.8 |  36.6 |
| leftover_kg    | 2026-10-01 | Thursday  | dinner    |  43.9 |  49.9 |  56   |
| leftover_kg    | 2026-10-01 | Thursday  | lunch     |  33.7 |  42.8 |  48.6 |
| leftover_kg    | 2026-10-02 | Friday    | breakfast |  18.1 |  27.9 |  39.6 |
| leftover_kg    | 2026-10-02 | Friday    | dinner    |  42.4 |  48.2 |  54.1 |
| leftover_kg    | 2026-10-02 | Friday    | lunch     |  36.5 |  46.5 |  52.8 |
| leftover_kg    | 2026-10-03 | Saturday  | breakfast |  18   |  27.8 |  39.4 |
| leftover_kg    | 2026-10-03 | Saturday  | dinner    |  39.9 |  45.4 |  50.9 |
| leftover_kg    | 2026-10-03 | Saturday  | lunch     |  39   |  49.6 |  56.3 |
| leftover_kg    | 2026-10-04 | Sunday    | breakfast |  22.6 |  34.8 |  49.4 |
| leftover_kg    | 2026-10-04 | Sunday    | dinner    |  39.6 |  45.1 |  50.6 |
| leftover_kg    | 2026-10-04 | Sunday    | lunch     |  25.9 |  33   |  37.5 |
| leftover_kg    | 2026-10-05 | Monday    | breakfast |  13.8 |  21.4 |  30.3 |
| leftover_kg    | 2026-10-05 | Monday    | dinner    |  41.3 |  46.9 |  52.6 |
| leftover_kg    | 2026-10-05 | Monday    | lunch     |  34.5 |  43.9 |  49.9 |
| leftover_kg    | 2026-10-06 | Tuesday   | breakfast |  17.3 |  26.7 |  37.9 |
| leftover_kg    | 2026-10-06 | Tuesday   | dinner    |  38.5 |  43.8 |  49.2 |
| leftover_kg    | 2026-10-06 | Tuesday   | lunch     |  33.7 |  42.9 |  48.6 |
| leftover_kg    | 2026-10-07 | Wednesday | breakfast |  14.4 |  22.3 |  31.6 |
| leftover_kg    | 2026-10-07 | Wednesday | dinner    |  40.9 |  46.5 |  52.2 |
| leftover_kg    | 2026-10-07 | Wednesday | lunch     |  34.8 |  44.3 |  50.2 |
