from types import SimpleNamespace

import numpy as np
import pytest

from eval_report import build_tables, count_instances, metrics_from_val, report_md


def run(setup, seed, overall, rice, curd=None):
    pc = {"rice": {"mask_mAP50": rice + 0.1, "mask_mAP50_95": rice}}
    if curd is not None:
        pc["curd"] = {"mask_mAP50": curd + 0.1, "mask_mAP50_95": curd}
    return {"setup": setup, "seed": seed, "mask_mAP50": overall + 0.1, "mask_mAP50_95": overall,
            "per_class": pc, "test_instances": {"rice": 40, "curd": 0, "sabzi": 12}, "synthetic": True}


def test_tables_mean_and_range():
    runs = [run("web_mess", 0, 0.5, 0.6), run("web_mess", 1, 0.4, 0.5), run("web_mess", 2, 0.3, 0.7),
            run("web_only", 0, 0.2, 0.3)]
    ablation, per_class = build_tables(runs)
    a = {(r["setup"], r["metric"]): r for r in ablation}
    wm = a[("web_mess", "mask_mAP50_95")]
    assert wm["mean"] == pytest.approx(0.4) and wm["min"] == 0.3 and wm["max"] == 0.5 and wm["seeds"] == "0 1 2"
    assert a[("web_mess", "food_mask_mAP50_95")]["mean"] == pytest.approx(0.6)
    pc = {(r["setup"], r["cls"]): r for r in per_class}
    assert pc[("web_mess", "rice")]["mAP50_95_mean"] == pytest.approx(0.6)
    assert "mAP50_mean" not in pc[("web_mess", "curd")]
    md = report_md(ablation, per_class, synthetic=True)
    assert "SYNTHETIC" in md and "Only 1 seed" in md and "no test examples" in md and "sabzi" in md


def test_food_only_skips_thali():
    r = run("web_mess", 0, 0.3, 0.6, curd=0.2)
    r["per_class"]["thali"] = {"mask_mAP50": 0.9, "mask_mAP50_95": 0.9}
    build_tables([r])
    assert r["food_mask_mAP50_95"] == pytest.approx(0.4)


def test_metrics_from_fake_val_result():
    seg = SimpleNamespace(map50=0.6, map=0.4, ap_class_index=np.array([0, 3]), ap50=np.array([0.7, 0.5]),
                          ap=np.array([0.45, 0.35]))
    r = SimpleNamespace(seg=seg, box=SimpleNamespace(map50=0.65, map=0.42))
    m = metrics_from_val(r, ["rice", "flatbread", "dal_legume", "sabzi"])
    assert m["per_class"] == {"rice": {"mask_mAP50": 0.7, "mask_mAP50_95": 0.45},
                              "sabzi": {"mask_mAP50": 0.5, "mask_mAP50_95": 0.35}}


def test_count_instances(tmp_path):
    (tmp_path / "a.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.1 0.1 0.2 0.1 0.2 0.2\n")
    (tmp_path / "b.txt").write_text("")
    assert count_instances(tmp_path, ["rice", "flatbread"]) == {"rice": 1, "flatbread": 1}
