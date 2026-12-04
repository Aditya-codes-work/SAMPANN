import numpy as np
from PIL import Image

from heuristic_segmenter import MODEL_VERSION, HeuristicSegmenter, classify
from leftover_signal import make_segmenter


def _img(fill, size=100):
    return np.full((size, size, 3), fill, dtype=np.uint8)


def test_smooth_plate_is_not_food():
    assert classify(_img((200, 200, 205))) == {}


def test_colour_classes():
    a = _img((200, 200, 205))
    a[:50, :50] = (225, 165, 30)     # dal
    a[:50, 50:] = (70, 140, 40)      # sabzi
    a[50:, :50] = (215, 170, 115)    # roti
    rng = np.random.default_rng(0)
    rice = np.full((50, 50, 3), 245) + rng.integers(-60, 10, size=(50, 50, 1))
    a[50:, 50:] = rice.clip(0, 255)
    m = classify(a)
    assert set(m) == {"dal_legume", "sabzi", "flatbread", "rice"}
    # no pixel in two classes
    assert sum(x.astype(int) for x in m.values()).max() == 1
    assert m["dal_legume"][10, 10] and m["sabzi"][10, 90] and m["flatbread"][90, 10]


def test_segmenter_call_shape_and_overlay(tmp_path):
    a = _img((200, 200, 205), 200)
    a[20:120, 20:120] = (70, 140, 40)
    p = tmp_path / "x.png"
    Image.fromarray(a).save(p)
    dets, shape = HeuristicSegmenter()(str(p), tmp_path / "ov")
    assert shape == (200, 200)
    assert [d.cls for d in dets] == ["sabzi"]
    assert dets[0].mask.shape == shape
    assert (tmp_path / "ov" / "x.png").exists()


def test_make_segmenter_falls_back(tmp_path):
    seg, version = make_segmenter(None)
    assert version == MODEL_VERSION and isinstance(seg, HeuristicSegmenter)
    seg, version = make_segmenter(tmp_path / "missing.pt")
    assert version == MODEL_VERSION
