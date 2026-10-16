# A real register SYNTHETIC plates (SYNTHETIC)
**SYNTHETIC: at least one input (usually the plate measurements) is generated. No number here describes the real mess.**
Register meals: 14. Special meals excluded from trends: 1.
## Checks
- Register dishes matched through the alias table or the printed menu: 106 of 106. Unmatched: none.
- Menu dish names with more than one class: none.
- Meals where under half the dishes are on that day's printed menu: 2026-10-14 dinner (11%).

## Meals
| date | meal | n_plates | is_special | plate_waste_kg | status |
|---|---|---|---|---|---|
| 2026-10-12 | breakfast | 11 | False | 3.1 | split |
| 2026-10-12 | dinner | 19 | False | 6.8 | split |
| 2026-10-12 | lunch | 22 | False | 5.3 | split |
| 2026-10-13 | breakfast | 14 | False | 3.3 | split |
| 2026-10-13 | dinner | 7 | False | 7.2 | split |
| 2026-10-13 | lunch | 19 | False | 7.6 | split |
| 2026-10-14 | breakfast | 16 | False | 2.8 | split |
| 2026-10-14 | dinner | 9 | True | 8.9 | split |
| 2026-10-14 | lunch | 22 | False | 6.5 | split |
| 2026-10-15 | breakfast | 20 | False | 3.1 | split |
| 2026-10-15 | dinner | 5 | False | 6.9 | split |
| 2026-10-15 | lunch | 21 | False | 5.6 | split |
| 2026-10-16 | breakfast | 16 | False | 4.8 | split |
| 2026-10-16 | lunch | 4 | False | 4.8 | split |

## Trend labels
| trend | count |
|---|---|
| insufficient | 46 |
| one-off | 2 |

## Limits
- Area share is used as mass share (density 1.0 for every class).
- Assumes the bin holds only thali leftovers (not checked yet).
- Per-dish kg can't be validated on real data: per-meal totals match by construction.
- Trend thresholds are untuned placeholders.
