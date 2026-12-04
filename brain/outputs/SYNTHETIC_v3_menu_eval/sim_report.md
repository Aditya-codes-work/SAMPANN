**SYNTHETIC: generated data, only tests the code. Says nothing about the real mess.**

# Menu engine in the simulator (5 seeds, weeks 2026-10-05 to 2026-11-23)

**In a simulator calibrated to six months of real waste data, the engine's menus cut expected waste
(plate waste + pot leftover) by 4.0% against the historical menu (range 2.0% to
5.2% across seeds), with 0 rule violations.**
This is a simulator result: the dish layer (which dish is popular, which is wasted) is assumed.

## By seed (kg over all weeks)
|   seed |   engine_kg |   historical_kg |   random_kg |   reduction_vs_historical_pct |   reduction_vs_random_pct |
|-------:|------------:|----------------:|------------:|------------------------------:|--------------------------:|
|      7 |     16279.6 |         17112.8 |     17045.4 |                           4.9 |                       4.5 |
|     11 |     16387   |         17289.9 |     16965.5 |                           5.2 |                       3.4 |
|     23 |     16396.3 |         16927   |     17071   |                           3.1 |                       4   |
|     42 |     16636.9 |         16974.8 |     17106.7 |                           2   |                       2.7 |
|    101 |     16233   |         17031.2 |     16999.5 |                           4.7 |                       4.5 |

The engine beats on average 100% of 100 random valid menus per week.

## Rule violations (all weeks, all seeds)
| method                 |   total |
|:-----------------------|--------:|
| engine                 |    0    |
| historical             | 2521    |
| random (mean of total) |  116.98 |

## Planted dishes (servings over all weeks)
| method     |   planted_high_waste_served |   planted_popular_served |
|:-----------|----------------------------:|-------------------------:|
| engine     |                          21 |                      185 |
| historical |                         107 |                      124 |
The planted high-waste dishes should be served less by the engine than in the historical menu,
and the planted popular dishes about as often or more.
