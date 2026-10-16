import csv

from make_synthetic import default_meals, generate, write_outputs
from datetime import date


def test_synthetic_rows_are_labelled(tmp_path):
    s, m, truth = generate(default_meals(date(2026, 10, 12), 2))
    assert s and m and truth
    assert all(r["is_synthetic"] == "true" for r in s + m)
    assert all(r["model_version"] == "SYNTHETIC" for r in s)
    ok = {r["pair_id"] for r in s if r["status"] == "ok"}
    assert {r["pair_id"] for r in m} <= ok
    write_outputs(tmp_path, s, m)
    with open(tmp_path / "plate_measurements.csv") as f:
        assert len(list(csv.DictReader(f))) == len(m)
