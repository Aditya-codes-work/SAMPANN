**SYNTHETIC: generated data, only tests the code. Says nothing about the real mess.**

# Retrain report (20261017_0102)

Data: 2026-04-01 to 2026-09-30, 540 meals, 3601 usable dish rows.
Test months (each trained only on the months before it): 2026-07, 2026-08, 2026-09.
Rows where the dish ran out (leftover 0): 17%. On those rows served kg is less than real demand, so forecasts lean low.

## Headcount (WAPE = total abs error / total actual, lower is better)
| model | wape | mae |
|---|---|---|
| ridge | 0.0741 | 25.1701 |
| xgboost | 0.0982 | 32.7747 |
| baseline_recent | 0.1079 | 36.7379 |
| baseline_mean | 0.1107 | 38.8306 |
| random_forest | 0.1171 | 39.2028 |
| lightgbm | 0.1308 | 44.2033 |

Shipped: **ridge**. new.

## Demand: served kg per head per dish (WAPE on kg, using the real headcount)
| model | wape | mae_kg | mae_g_per_head |
|---|---|---|---|
| ridge | 0.0672 | 1.8596 | 5.5807 |
| baseline_mean | 0.0675 | 1.8712 | 5.6045 |
| lightgbm | 0.0710 | 1.9682 | 5.8991 |
| xgboost | 0.0718 | 1.9875 | 5.9912 |
| random_forest | 0.0720 | 1.9966 | 5.9686 |
| baseline_recent | 0.0746 | 2.0694 | 6.2291 |

Shipped: **baseline_mean**. new.

## Cook-kg ranges (using the forecast headcount)
Coverage = share of dish-meals where served kg was at or below that line. P80 should be near 0.80.

| method | quantile | pinball kg | coverage |
|---|---|---|---|
| empirical_quantile | P50 | 1.401 | 0.422 |
| empirical_quantile | P80 | 1.143 | 0.890 |
| empirical_quantile | P90 | 0.837 | 0.965 |
| lightgbm | P50 | 1.433 | 0.420 |
| lightgbm | P80 | 1.155 | 0.890 |
| lightgbm | P90 | 0.847 | 0.965 |

Shipped: **empirical_quantile** (lowest average pinball loss).

## Staff overrides
No overrides with matching actuals yet.
