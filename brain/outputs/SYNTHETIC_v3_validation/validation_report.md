**SYNTHETIC validation. Generator calibrated on real Apr-Jun 2026 only, tested on real Jul-Sep 2026.**

# Is the synthetic data honest? (5 seeds: 7, 11, 23, 42, 101)

## 1. Means and spread on real Jul-Sep (term days pass if within 10%)
Term-day means within 10%: 20 of 30 checks.
| term       | meal      | target         |   real_mean |   syn_mean |   mean_diff_pct |   ks_p |
|:-----------|:----------|:---------------|------------:|-----------:|----------------:|-------:|
| summer_sem | breakfast | leftover_kg    |        5.94 |       5.13 |          -13.54 |   0.35 |
| summer_sem | breakfast | plate_waste_kg |       10.48 |       8.47 |          -19.22 |   0.01 |
| summer_sem | dinner    | leftover_kg    |       14.01 |      12.46 |          -11.04 |   0.06 |
| summer_sem | dinner    | plate_waste_kg |       16.02 |      15.43 |           -3.72 |   0.33 |
| summer_sem | lunch     | leftover_kg    |        9.73 |       9.92 |            1.88 |   0.3  |
| summer_sem | lunch     | plate_waste_kg |       17.89 |      13.21 |          -26.1  |   0    |
| term       | breakfast | leftover_kg    |       19.84 |      14.55 |          -26.66 |   0    |
| term       | breakfast | plate_waste_kg |       51.88 |      45.46 |          -12.36 |   0    |
| term       | dinner    | leftover_kg    |       39.91 |      42.89 |            7.48 |   0.01 |
| term       | dinner    | plate_waste_kg |       76.41 |      78.6  |            2.86 |   0.49 |
| term       | lunch     | leftover_kg    |       35.19 |      33.92 |           -3.62 |   0.03 |
| term       | lunch     | plate_waste_kg |       78.18 |      74.43 |           -4.8  |   0    |

## 2. Shape
| check                                       | value                                     |
|:--------------------------------------------|:------------------------------------------|
| lag-1 autocorr (leftover_kg) real vs syn    | 0.09 vs 0.03                              |
| lag-1 autocorr (plate_waste_kg) real vs syn | 0.50 vs 0.37                              |
| lag-7 autocorr (leftover_kg) real vs syn    | -0.11 vs 0.21                             |
| lag-7 autocorr (plate_waste_kg) real vs syn | 0.04 vs 0.14                              |
| weekday profile corr (leftover_kg)          | 0.50 (real Apr-Jun vs real Jul-Sep: 0.35) |
| weekday profile corr (plate_waste_kg)       | 0.39 (real Apr-Jun vs real Jul-Sep: 0.50) |

Leftover category shares, term days Jul-Sep (pass if within 2 points). real_apr_jun_share is what
the generator was calibrated to: the real split itself moved after hall-wise logging began in late August.
| category   |   real_share |   syn_share |   diff_points |   real_apr_jun_share |
|:-----------|-------------:|------------:|--------------:|---------------------:|
| dal_legume |        0.318 |       0.196 |        -12.22 |                0.197 |
| drink      |        0.02  |       0     |         -2    |                0.016 |
| egg_cooked |        0.065 |       0.052 |         -1.34 |                0.051 |
| flatbread  |        0.097 |       0.117 |          2    |                0.116 |
| grain_dish |        0.05  |       0.024 |         -2.6  |                0.023 |
| rice       |        0.145 |       0.166 |          2.1  |                0.164 |
| sabzi      |        0.255 |       0.391 |         13.58 |                0.388 |
| salad      |        0.013 |       0.002 |         -1.1  |                0     |
| sweet      |        0.028 |       0.043 |          1.6  |                0.043 |

## 3. Train on synthetic, test on real (WAPE on real Jul-Sep, lower is better)
Best model per training set:
| target         | train_set                      | model         |   wape_real_jul_sep |
|:---------------|:-------------------------------|:--------------|--------------------:|
| leftover_kg    | real + synthetic back-cast     | baseline_mean |               0.203 |
| leftover_kg    | train on real (Apr-Jun)        | ridge         |               0.202 |
| leftover_kg    | train on synthetic only (TSTR) | baseline_mean |               0.204 |
| plate_waste_kg | real + synthetic back-cast     | ridge         |               0.1   |
| plate_waste_kg | train on real (Apr-Jun)        | ridge         |               0.095 |
| plate_waste_kg | train on synthetic only (TSTR) | xgboost       |               0.1   |

Same model, three training sets:
| target         | model         |   real + synthetic back-cast |   train on real (Apr-Jun) |   train on synthetic only (TSTR) |
|:---------------|:--------------|-----------------------------:|--------------------------:|---------------------------------:|
| leftover_kg    | baseline_mean |                        0.203 |                     0.217 |                            0.204 |
| leftover_kg    | xgboost       |                        0.207 |                     0.221 |                            0.205 |
| plate_waste_kg | baseline_mean |                        0.124 |                     0.128 |                            0.126 |
| plate_waste_kg | xgboost       |                        0.1   |                     0.106 |                            0.1   |

## 4. Can a classifier tell real from synthetic? (AUC 0.5 = no, 1.0 = always)
|   seed |   auc_mean |   auc_sd |   rows_real |   rows_syn |
|-------:|-----------:|---------:|------------:|-----------:|
|      7 |      0.532 |    0.061 |         507 |        549 |
|     11 |      0.563 |    0.064 |         507 |        549 |
|     23 |      0.61  |    0.055 |         507 |        549 |
|     42 |      0.563 |    0.08  |         507 |        549 |
|    101 |      0.55  |    0.081 |         507 |        549 |

## 5. Continuity at 1 October (final data, calibrated on Apr-Sep)
| meal      | target         |   real_17_30_sep |   syn_1_14_oct |   jump_pct |
|:----------|:---------------|-----------------:|---------------:|-----------:|
| breakfast | plate_waste_kg |             56.9 |           51.2 |      -10.1 |
| breakfast | leftover_kg    |             18.1 |           18.9 |        4.5 |
| lunch     | plate_waste_kg |             81.1 |           76   |       -6.2 |
| lunch     | leftover_kg    |             37.3 |           31.9 |      -14.7 |
| dinner    | plate_waste_kg |             86.4 |           78.2 |       -9.6 |
| dinner    | leftover_kg    |             38.1 |           35.3 |       -7.3 |

## 6. Attendance assumption: what it implies per diner
|   attendance_x | meal      |   diners |   plate_waste_g_per_diner |   pot_leftover_g_per_diner |
|---------------:|:----------|---------:|--------------------------:|---------------------------:|
|            0.8 | breakfast |     3920 |                      12.4 |                        4.4 |
|            0.8 | lunch     |     5390 |                      14.1 |                        6.3 |
|            0.8 | dinner    |     5880 |                      13   |                        7   |
|            1   | breakfast |     4900 |                      10   |                        3.5 |
|            1   | lunch     |     6737 |                      11.2 |                        5.1 |
|            1   | dinner    |     7350 |                      10.4 |                        5.6 |
|            1.2 | breakfast |     5880 |                       8.3 |                        2.9 |
|            1.2 | lunch     |     8085 |                       9.4 |                        4.2 |
|            1.2 | dinner    |     8820 |                       8.7 |                        4.6 |

## What cannot be validated
The dish layer (which dish is popular or wasted), headcount, cooked kg, the back-cast years and the
whole of October and November are assumptions until real data arrives. Only campus plate waste and
pot leftover per meal, the hall spread of leftovers and the leftover category split are checked.
