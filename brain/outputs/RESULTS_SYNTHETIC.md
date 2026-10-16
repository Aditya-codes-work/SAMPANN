# Results so far (SYNTHETIC)

All plate measurements behind these numbers are generated, so they only test the code and
show how the method behaves under the generator's assumptions (`synthetic` in
`config.yaml`). They don't say anything about the real mess.

- Run A: the 14 real register meals (real plate waste kg and real dishes) with generated plates.
- Run B: 8 weeks, everything generated.

## Run on the real register (A)

- All 14 meals (12 Oct breakfast to 16 Oct lunch) get split into per-dish kg. All 106 dish
  entries resolve to a dish and class: 67 directly from the printed menu, 39 through
  `mappings/dish_aliases.csv` (this includes drinks).
- 14 Oct dinner is the only meal where under half the dishes are on the printed menu (11%).
  It's in `special_meals.csv`, so it is split but kept out of trends.
- 46 of 48 dish/meal pairs are `insufficient`, which is expected with 14 meals. Chapati (lunch)
  and Curd (breakfast) have 4 appearances and come out `one-off`.

## Split error vs plates per meal

From `sample_size_check.py`, run A meals, 10 repeats each. WAPE = total absolute kg error /
total true kg. "Equal split" divides the meal's kg equally across its classes.

| Plates per meal | Area share, density 1.0 | Area share, true density | Equal split |
|---|---|---|---|
| 5 | 0.43 | 0.39 | 0.27 |
| 10 | 0.34 | 0.30 | 0.28 |
| 25 | 0.24 | 0.18 | 0.27 |
| 50 | 0.21 | 0.12 | 0.28 |
| 100 | 0.18 | 0.08 | 0.27 |

Below about 25 photographed plates per meal the area split is no better than an equal split.
Above that it pulls ahead, and getting the densities right matters more as plates increase.
With the demo's 5-25 plates per meal the split's WAPE is 0.34 (A) and 0.31 (B), against 0.26
and 0.25 for the equal split.

Caveat: the generator gives all classes similar waste by default, which flatters the equal
split. Real waste is probably more uneven, but we haven't checked.

## Trends and suggestions (B, 84 dish/meal pairs)

- Ghiya kofta (dinner) and Dal bukhara (dinner), both planted, are flagged `persistent`.
  Suggested swaps: Kadhai soya and Dal punjabi.
- Macaroni was planted too but isn't found. It falls in `other` along with bread, egg and
  fruit, so the group only came out `one-off`. It would need its own vision class.
- 5 dish/meal pairs are `persistent` without being planted (Black chana, Rajma masala, Jeera
  rice, Naan, and a salad/dessert group), and 49 of 84 are `one-off`. A `margin` of 0.25 is
  smaller than the split noise at 5-25 plates, so the thresholds need real history or more
  plates before the flags mean much.

## Takeaway for data collection

Aim for 25+ photo pairs per meal. Weighing dishes separately for a few meals would be the
first real check of the split.
