**SYNTHETIC: generated data, only tests the code. Says nothing about the real mess.**

# Waste insights

## Flags
| flag            |   count |
|:----------------|--------:|
| demand_down     |       5 |
| demand_up       |       6 |
| high_bin_rate   |       3 |
| inseparable     |       6 |
| leftover_up     |       5 |
| taken_not_eaten |       7 |

## Highest bin rates (register only, top 10)
| dish             | category    |   bin_rate |   n_meals | inseparable_group   | low_data   |
|:-----------------|:------------|-----------:|----------:|:--------------------|:-----------|
| Macaroni         | grain_dish  |     0.3302 |        34 |                     | False      |
| Dal bukhara      | dal_legume  |     0.3302 |        31 |                     | False      |
| Ghiya kofta      | sabzi       |     0.2972 |        29 |                     | False      |
| Laccha onion     | salad       |     0.2143 |        65 |                     | False      |
| Tossed salad     | salad       |     0.1878 |        26 |                     | False      |
| Fryums           | fried_snack |     0.1808 |        51 |                     | False      |
| Green salad      | salad       |     0.1795 |       126 |                     | False      |
| Besan barfi      | sweet       |     0.1513 |        18 |                     | False      |
| Three bean salad | salad       |     0.147  |        29 |                     | False      |
| Kadhai soya      | sabzi       |     0.136  |        30 |                     | False      |

## Register-only vs vision-assisted, per class
| vision_class   |   meals |   mean_kg_register_only |   mean_kg_vision |   mean_abs_diff_kg |   correlation |
|:---------------|--------:|------------------------:|-----------------:|-------------------:|--------------:|
| curd           |      70 |                   2.109 |            1.862 |              0.464 |         0.705 |
| dal_legume     |     122 |                   4.949 |            5.41  |              0.824 |         0.969 |
| flatbread      |     174 |                   3.448 |            2.791 |              0.746 |         0.759 |
| other          |     183 |                   5.465 |            5.519 |              0.826 |         0.974 |
| rice           |     122 |                   5.437 |            5.395 |              0.704 |         0.79  |
| sabzi          |     112 |                   4.318 |            4.948 |              1.016 |         0.939 |

## What moves the demand forecast most (SHAP, LightGBM)
| feature      |   mean_abs_effect_g_per_head |
|:-------------|-----------------------------:|
| dish         |                        16.75 |
| category     |                        10.83 |
| pop_any      |                         3.03 |
| pop_last     |                         2.63 |
| cat_pop_last |                         0.59 |
| partner_pop  |                         0.38 |
| n_prev       |                         0.36 |
| weekday      |                         0.28 |

## SYNTHETIC: both bin splits against the generator's true values
| method          |   wape_vs_truth |   rows | is_synthetic   |
|:----------------|----------------:|-------:|:---------------|
| register_only   |          0.1406 |    783 | True           |
| vision_assisted |          0.1084 |    783 | True           |

## SYNTHETIC: were the planted dishes found?
| dish        | planted                   |   rank_by_bin_rate | flags                      | is_synthetic   |
|:------------|:--------------------------|-------------------:|:---------------------------|:---------------|
| Dal bukhara | high bin rate             |                  2 | high_bin_rate              | True           |
| Ghiya kofta | high bin rate             |                  3 | demand_down; high_bin_rate | True           |
| Kadhai soya | demand drop in last month |                 10 | demand_down; leftover_up   | True           |
| Macaroni    | high bin rate             |                  1 | demand_up; high_bin_rate   | True           |
