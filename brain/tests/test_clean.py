import numpy as np
import pandas as pd
import pytest

import convert_old
from clean_data import load_and_clean
from utils import InputError, parse_dates, parse_kg, resolve


def test_parse_kg():
    assert parse_kg("3.1") == 3.1
    assert parse_kg("3.1 kg") == 3.1
    assert parse_kg("750 g") == 0.75
    assert parse_kg("750gm") == 0.75
    assert parse_kg("Nil") == 0.0
    assert parse_kg("1,5") == 1.5
    assert np.isnan(parse_kg(""))
    with pytest.raises(InputError):
        parse_kg("about two")


def test_parse_dates():
    s = pd.Series(["2026-10-15", "15.10.26", "16/10/2026"])
    assert list(parse_dates(s, "x")) == ["2026-10-15", "2026-10-15", "2026-10-16"]


def test_converted_register_resolves():
    d = load_and_clean("data/real")
    unknown = d["issues"][d["issues"]["problem"].str.contains("not in mappings")]
    assert unknown.empty, unknown
    assert len(d["meals"]) == 14
    reg = pd.read_csv(resolve("data/v1_format/register.csv"))
    pw = reg[reg["record_type"] == "plate_waste"].set_index(["date", "meal"])["kg"]
    got = d["meals"].set_index(["date", "meal"])["bin_kg"]
    assert np.allclose(got.loc[pw.index].values, pw.values)
    # pav bhaji on monday lunch is written "Pav; bhaji" in the register
    p = d["production"]
    assert "Pav bhaji" in set(p[(p["date"] == "2026-10-12") & (p["meal"] == "lunch")]["dish"])


def write(folder, meals, prod):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meals).to_csv(folder / "meals.csv", index=False)
    pd.DataFrame(prod).to_csv(folder / "production.csv", index=False)
    return folder


def base_meals():
    return [{"date": "2026-10-12", "meal": "Lunch", "headcount": 400, "bin_kg": "5.3", "special_day": ""},
            {"date": "13.10.26", "meal": "lunch", "headcount": 410, "bin_kg": "6 kg", "special_day": "exam"}]


def test_messy_rows(tmp_path):
    prod = [
        {"date": "2026-10-12", "meal": "lunch", "dish": "chapathi", "cooked_kg": "40", "leftover_kg": "Nil"},
        {"date": "2026-10-12", "meal": "lunch", "dish": "Plain rice", "cooked_kg": "60", "leftover_kg": "8000 g"},
        {"date": "2026-10-12", "meal": "lunch", "dish": "Rajma masala", "cooked_kg": "30", "leftover_kg": "40"},
        {"date": "2026-10-13", "meal": "lunch", "dish": "Mutter paneer", "cooked_kg": "30", "leftover_kg": "6", "leftover_group": "g1"},
        {"date": "2026-10-13", "meal": "lunch", "dish": "Black masoor ki dal", "cooked_kg": "10", "leftover_kg": "6", "leftover_group": "g1"},
        {"date": "2026-10-13", "meal": "lunch", "dish": "Jeera rice", "cooked_kg": "20", "leftover_kg": "1"},
        {"date": "2026-10-13", "meal": "lunch", "dish": "Jeera rice", "cooked_kg": "5", "leftover_kg": "1"},
        {"date": "2026-10-13", "meal": "lunch", "dish": "Mystery curry", "cooked_kg": "5", "leftover_kg": "1"},
    ]
    d = load_and_clean(write(tmp_path / "messy", base_meals(), prod))
    p = d["production"].set_index(["date", "dish"])
    assert p.loc[("2026-10-12", "Chapati"), "leftover_kg"] == 0.0
    assert p.loc[("2026-10-12", "Chapati"), "ran_out"]
    assert p.loc[("2026-10-12", "Plain rice"), "leftover_kg"] == 8.0
    assert not p.loc[("2026-10-12", "Rajma masala"), "usable"]   # leftover more than cooked
    assert p.loc[("2026-10-13", "Mutter paneer"), "leftover_kg"] == pytest.approx(4.5)
    assert p.loc[("2026-10-13", "Black masoor ki dal"), "leftover_kg"] == pytest.approx(1.5)
    assert p.loc[("2026-10-13", "Jeera rice"), "cooked_kg"] == 25   # two rows added up
    assert p.loc[("2026-10-13", "Mystery curry"), "category"] == "unknown"
    assert d["meals"]["special_day"].tolist() == ["normal", "exam"]
    assert d["meals"]["bin_kg"].tolist() == [5.3, 6.0]


def test_bad_inputs(tmp_path):
    prod = [{"date": "2026-10-12", "meal": "lunch", "dish": "Chapati", "cooked_kg": "40", "leftover_kg": "1"}]
    meals = base_meals()
    meals[0]["meal"] = "brunch"
    with pytest.raises(InputError, match="unknown meal"):
        load_and_clean(write(tmp_path / "a", meals, prod))
    with pytest.raises(InputError, match="missing columns"):
        load_and_clean(write(tmp_path / "b", base_meals(), [{"date": "2026-10-12", "meal": "lunch", "dish": "x"}]))
    mixed = [dict(m, is_synthetic=v) for m, v in zip(base_meals(), [True, False])]
    with pytest.raises(InputError, match="mixes synthetic and real"):
        load_and_clean(write(tmp_path / "c", mixed, prod))


def test_outlier_marked(tmp_path):
    meals, prod = [], []
    for i in range(10):
        date = f"2026-10-{i + 1:02d}"
        meals.append({"date": date, "meal": "lunch", "headcount": 400, "bin_kg": 5, "special_day": ""})
        cooked = 150 if i == 5 else 45 + i * 0.5    # one typo
        prod.append({"date": date, "meal": "lunch", "dish": "Plain rice", "cooked_kg": cooked, "leftover_kg": 5})
    d = load_and_clean(write(tmp_path / "o", meals, prod))
    p = d["production"]
    assert p["is_outlier"].sum() == 1
    assert not p.loc[p["cooked_kg"] == 150, "usable"].iloc[0]
