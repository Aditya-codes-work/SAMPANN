import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure_pairs import Detection, measure_image

def test_overlap_goes_to_higher_conf():
    a = np.zeros((10, 10), bool); a[:, :6] = True     # sabzi, cols 0-5
    b = np.zeros((10, 10), bool); b[:, 4:] = True     # dal, cols 4-9, overlaps cols 4-5
    m = measure_image([Detection("sabzi", 0.8, a), Detection("dal_legume", 0.5, b)],
                      {"sabzi", "dal_legume"}, None, (10, 10))
    assert m.food_px == {"sabzi": 60, "dal_legume": 40}
    assert sum(m.food_px.values()) == 100

def test_fully_covered_class_drops_out():
    a = np.ones((4, 4), bool)
    m = measure_image([Detection("dal_legume", 0.5, a), Detection("sabzi", 0.9, a)],
                      {"sabzi", "dal_legume"}, None, (4, 4))
    assert m.food_px == {"sabzi": 16}
