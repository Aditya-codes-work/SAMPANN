import io
import json

import numpy as np
import pytest
from PIL import Image

import groq_plate as gq

CLASSES = ["rice", "flatbread", "dal_legume", "sabzi", "curd", "other"]
ANSWER = {"plate_visible": True, "people_visible": False, "items": [
    {"cls": "dal_legume", "area_frac": 0.2, "leftover_level": 2, "confidence": 0.7},
    {"cls": "rice", "area_frac": 0.1, "leftover_level": 1, "confidence": 0.9}]}


def _img():
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), (200, 200, 205), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


class Resp:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload
        self.text = json.dumps(payload)

    def json(self):
        return self._p


class Session:
    def __init__(self, content=None, statuses=None):
        self.content = json.dumps(ANSWER) if content is None else content
        self.statuses = list(statuses or [])
        self.calls = []

    def post(self, url, json=None, timeout=None, headers=None):
        self.calls.append({"url": url, "body": json, "headers": headers})
        if self.statuses:
            st, msg = self.statuses.pop(0)
            return Resp(st, {"error": {"message": msg}})
        return Resp(200, {"model": json["model"], "choices": [{"message": {"content": self.content}}]})


@pytest.fixture(autouse=True)
def no_faces(monkeypatch):
    monkeypatch.setattr(gq, "count_faces", lambda b: 0)


def test_request_shape_and_rows(tmp_path):
    s = Session()
    r = gq.read_plate(_img(), api_key="gsk_SECRET", classes=CLASSES, cache_dir=tmp_path, session=s, model="m1")
    c = s.calls[0]
    assert c["headers"]["Authorization"] == "Bearer gsk_SECRET" and "SECRET" not in c["url"]
    b = c["body"]
    assert b["temperature"] == 0 and b["response_format"] == {"type": "json_object"} and b["model"] == "m1"
    assert b["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "dal_legume" in b["messages"][0]["content"][0]["text"]
    assert [i["cls"] for i in r.items] == ["rice", "dal_legume"] and r.model_version == "groq:m1"
    status, rows = gq.to_signal_rows(r, "2026-11-28", "lunch", "p1")
    assert sum(x["leftover_share"] for x in rows) == pytest.approx(1.0)


def test_cache_then_offline(tmp_path):
    gq.read_plate(_img(), api_key="gsk_K", classes=CLASSES, cache_dir=tmp_path, session=Session())
    f = next(tmp_path.glob("*.json"))
    assert "gsk_K" not in f.read_text()
    s = Session()
    r = gq.read_plate(_img(), classes=CLASSES, cache_dir=tmp_path, offline=True, session=s)
    assert r.cached and not s.calls


def test_messy_json_is_extracted():
    assert gq.extract_json('<think>hmm</think>\n```json\n{"items": []}\n```') == {"items": []}
    assert gq.extract_json('Sure! {"items": [1]} hope that helps') == {"items": [1]}
    with pytest.raises(gq.LLMError):
        gq.extract_json("no json here")


def test_reasoning_param_retry(tmp_path):
    s = Session(statuses=[(400, "`reasoning_effort` is not supported with this model")])
    r = gq.read_plate(_img(), api_key="k", classes=CLASSES, cache_dir=tmp_path, session=s)
    assert len(s.calls) == 2 and "reasoning_effort" in s.calls[0]["body"]
    assert "reasoning_effort" not in s.calls[1]["body"] and len(r.items) == 2


@pytest.mark.parametrize("status,msg,match", [
    (429, "rate", "limit"), (404, "nope", "not available"), (400, "The model x has been decommissioned", "not available"),
    (401, "Invalid API Key", "refused"), (503, "busy", "server error")])
def test_errors_readable_and_not_cached(tmp_path, status, msg, match):
    with pytest.raises(gq.LLMError, match=match):
        gq.read_plate(_img(), api_key="k", classes=CLASSES, cache_dir=tmp_path, session=Session(statuses=[(status, msg)]))
    assert not list(tmp_path.glob("*.json"))


def test_no_key_and_faces(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(gq.LLMError, match="API key"):
        gq.read_plate(_img(), classes=CLASSES, cache_dir=tmp_path)
    monkeypatch.setattr(gq, "count_faces", lambda b: 2)
    s = Session()
    with pytest.raises(gq.PrivacyError):
        gq.read_plate(_img(), api_key="k", classes=CLASSES, cache_dir=tmp_path, session=s)
    assert not s.calls
