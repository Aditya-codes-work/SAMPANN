import pandas as pd

import loaders
import normal_levels
import mess_export


def row(date, kg, item, source, reason="Catering Guarantee"):
    return {"Date": date, "Weight": kg, "Unit": "kg", "Food Item": item, "Food Item Category": "",
            "Loss Reason": reason, "Source": source}


def plate(date, kg):
    return row(date, kg, "Consumer Plate Waste", "Consumer Plate Waste", "Consumer Plate Waste")


def make_export(folder):
    old = "Catering/Meeting/Events"
    rows = [
        # 04/02 is 2 April (month first), dinner block, lunch block, breakfast block
        row("04/02/2026", 5.0, "Rice", old), plate("04/02/2026", 80.0),
        row("04/02/2026", 3.0, "Rice", old), row("04/02/2026", 1.0, "Food Sample", old), plate("04/02/2026", 70.0),
        row("04/02/2026", 238, "Veg Trimmings", old, "Trim Waste"), plate("04/02/2026", 40.0),
        # meals written in Source, and the lunch plate row typed twice
        row("04/03/2026", 2.0, "Rice", "Tejas Hall - Dinner"), plate("04/03/2026", 60.0),
        row("04/03/2026", 1.0, "Rice", "Tejas Hall - Lunch"), plate("04/03/2026", 50.0), plate("04/03/2026", 50.0),
    ]
    pd.DataFrame(rows).to_excel(folder / "April.xlsx", index=False)


def test_export_to_register(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "campus"
    raw.mkdir()
    out.mkdir()
    make_export(raw)
    (out / "corrections.csv").write_text("date,item,old_kg,new_kg,note\n2026-04-02,Veg Trimmings,238,23.8,typo\n")
    mess_export.convert(raw, out)

    # the output has to load with the normal register loader
    reg = loaders.load_register(out / "campus_register.csv")
    get = reg.set_index(["date", "meal", "record_type"])["kg"]
    assert get[("2026-04-02", "dinner", "plate_waste")] == 80.0
    assert get[("2026-04-02", "lunch", "kitchen_leftover")] == 3.0
    assert get[("2026-04-02", "lunch", "food_sample")] == 1.0
    assert get[("2026-04-02", "breakfast", "trim_waste")] == 23.8
    assert (reg["record_type"] == "plate_waste").sum() == 5
    halls = pd.read_csv(out / "hall_register.csv")
    assert set(halls["hall"]) == {"Tejas Hall"}
    issues = pd.read_csv(out / "export_issues.csv")
    assert issues["problem"].str.contains("second plate waste row").any()


def test_labels():
    row = {"n_meals": 20, "p10": 2.0, "median": 3.0, "p90": 4.0}
    assert normal_levels.label(1.0, row) == "low"
    assert normal_levels.label(3.0, row) == "normal"
    assert normal_levels.label(5.0, row) == "high"
    assert normal_levels.label(3.0, {**row, "n_meals": 3}) == "not enough data"
    assert normal_levels.label(3.0, None) == "no level"
