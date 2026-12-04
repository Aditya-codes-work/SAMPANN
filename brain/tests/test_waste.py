import pandas as pd

import convert_mess


def row(date, kg, item, source, reason="Catering Guarantee"):
    return {"Date": date, "Weight": kg, "Unit": "kg", "Food Item": item, "Food Item Category": "",
            "Loss Reason": reason, "Source": source}


def plate(date, kg):
    return row(date, kg, "Consumer Plate Waste", "Consumer Plate Waste", "Consumer Plate Waste")


def make_export(folder):
    old = "Catering/Meeting/Events"
    rows = [
        # 02 Apr written as 04/02: must come out as 2 April, not 4 February
        row("04/02/2026", 5.0, "Rice", old), plate("04/02/2026", 80.0),
        row("04/02/2026", 3.0, "Rice", old), row("04/02/2026", 1.0, "Food Sample", old), plate("04/02/2026", 70.0),
        row("04/02/2026", 238, "Veg Trimmings", old, "Trim Waste"), plate("04/02/2026", 40.0),
        # a day with meals written and a repeated plate row
        row("04/03/2026", 2.0, "Rice", "Tejas Hall - Dinner"), plate("04/03/2026", 60.0),
        row("04/03/2026", 1.0, "Dal", "Tejas Hall - Lunch"), plate("04/03/2026", 50.0), plate("04/03/2026", 50.0),
    ]
    pd.DataFrame(rows).to_excel(folder / "April.xlsx", index=False)


def test_convert(tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "campus"
    raw.mkdir()
    out.mkdir()
    make_export(raw)
    (out / "corrections.csv").write_text("date,item,old_kg,new_kg,note\n2026-04-02,Veg Trimmings,238,23.8,typo\n")
    meals = convert_mess.convert(raw, out).set_index(["date", "meal"])

    assert meals.loc[("2026-04-02", "dinner"), "plate_waste_kg"] == 80.0
    assert meals.loc[("2026-04-02", "lunch"), "leftover_kg"] == 3.0          # food sample not counted
    assert meals.loc[("2026-04-02", "lunch"), "food_sample_kg"] == 1.0
    assert meals.loc[("2026-04-02", "breakfast"), "trim_kg"] == 23.8         # correction applied
    assert (meals.reset_index()["meal_from"] == "position").sum() == 3
    assert meals.loc[("2026-04-03", "lunch"), "plate_waste_kg"] == 50.0
    assert meals.loc[("2026-04-03", "dinner"), "n_halls"] == 1
    assert len(meals) == 5                                                   # repeated plate row left out
    issues = pd.read_csv(out / "issues.csv")
    assert issues["problem"].str.contains("second plate waste row").any()
