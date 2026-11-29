import io
import json

import numpy as np
import pytest
from PIL import Image

import gemini_plate as gp

CLASSES = ["rice", "flatbread", "dal_legume", "sabzi", "curd", "other"]


def _jpeg(colour=(200, 200, 205)):
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), colour, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload
        self.content = json.dumps(payload).encode()

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, answer, status=200, model_version="gemini-2.5-flash-001"):
        self.calls = []
        self.answer, self.status, self.mv = answer, status, model_version

    def post(self, url, json=None, timeout=None, headers=None):
        self.calls.append({"url": url, "body": json, "headers": headers})
        if self.status != 200:
            return FakeResp(self.status, {"error": {"message": "nope"}})
        text = self.answer if isinstance(self.answer, str) else __import__("json").dumps(self.answer)
        return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": text}]}}], "modelVersion": self.mv})


ANSWER = {"plate_visible": True, "people_visible": False, "items": [
    {"cls": "rice", "area_frac": 0.12, "leftover_level": 2, "confidence": 0.8},
    {"cls": "sabzi", "area_frac": 0.04, "leftover_level": 1, "confidence": 0.6}]}


def test_request_is_fixed_and_key_in_header(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "count_faces", lambda b: 0)
    s = FakeSession(ANSWER)
    r = gp.read_plate(_jpeg(), api_key="SECRET", classes=CLASSES, cache_dir=tmp_path, session=s)
    call = s.calls[0]
    assert "SECRET" not in call["url"] and call["headers"]["x-goog-api-key"] == "SECRET"
    cfg = call["body"]["generationConfig"]
    assert cfg["temperature"] == 0 and cfg["responseMimeType"] == "application/json"
    enum = cfg["responseSchema"]["properties"]["items"]["items"]["properties"]["cls"]["enum"]
    assert enum == CLASSES
    assert call["body"]["contents"][0]["parts"][0]["text"] == gp.PROMPT
    assert [i["cls"] for i in r.items] == ["rice", "sabzi"]
    assert r.model_version == "gemini:gemini-2.5-flash-001" and not r.cached


def test_cache_hit_needs_no_key_or_network(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "count_faces", lambda b: 0)
    gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=FakeSession(ANSWER))
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and "K" not in files[0].read_text().replace("KEY", "")
    s = FakeSession(ANSWER)
    r = gp.read_plate(_jpeg(), api_key=None, classes=CLASSES, cache_dir=tmp_path, offline=True, session=s)
    assert r.cached and not s.calls and len(r.items) == 2


def test_offline_without_cache_and_no_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(gp.GeminiError, match="offline"):
        gp.read_plate(_jpeg(), classes=CLASSES, cache_dir=tmp_path, offline=True)
    with pytest.raises(gp.GeminiError, match="API key"):
        gp.read_plate(_jpeg(), classes=CLASSES, cache_dir=tmp_path)


def test_faces_block_sending(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "count_faces", lambda b: 1)
    s = FakeSession(ANSWER)
    with pytest.raises(gp.PrivacyError):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=s)
    assert not s.calls
    monkeypatch.setattr(gp, "count_faces", lambda b: None)   # no OpenCV: refuse unless allowed
    with pytest.raises(gp.PrivacyError):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=s)


def test_prepare_image_strips_exif_and_resizes():
    img = Image.new("RGB", (3000, 1500), (10, 20, 30))
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    out = Image.open(io.BytesIO(gp.prepare_image(buf.getvalue())))
    assert max(out.size) == gp.MAX_SIDE and not out.getexif()


def test_validate_cleans_bad_answers():
    items, warns = gp.validate({"items": [
        {"cls": "pizza", "area_frac": 0.1, "leftover_level": 1, "confidence": 0.5},
        {"cls": "rice", "area_frac": 0.9, "leftover_level": 5, "confidence": 2},
        {"cls": "rice", "area_frac": 0.3, "leftover_level": 1, "confidence": 0.1},
        {"cls": "dal_legume", "area_frac": 0.6, "leftover_level": 2, "confidence": 0.5},
        {"cls": "curd", "area_frac": "x", "leftover_level": 1, "confidence": 0.5}]}, CLASSES)
    assert [i["cls"] for i in items] == ["rice", "dal_legume"]
    assert sum(i["area_frac"] for i in items) == pytest.approx(1.0)
    assert items[0]["leftover_level"] == 3 and items[0]["confidence"] == 1.0
    assert any("pizza" in w for w in warns)


def test_signal_rows_match_contract():
    from leftover_signal import SIGNAL_COLUMNS, STATUS_COLUMNS
    r = gp.GeminiReading([{"cls": "rice", "area_frac": 0.3, "leftover_level": 2, "confidence": 0.8},
                          {"cls": "curd", "area_frac": 0.1, "leftover_level": 1, "confidence": 0.5}],
                         True, False, "gemini:m", False)
    status, rows = gp.to_signal_rows(r, "2026-11-27", "lunch", "p1")
    assert list(status) == STATUS_COLUMNS and all(list(x) == SIGNAL_COLUMNS for x in rows)
    assert sum(x["leftover_share"] for x in rows) == pytest.approx(1.0)
    empty_status, empty = gp.to_signal_rows(gp.GeminiReading([], True, False, "gemini:m", False), "d", "lunch", "p2")
    assert empty == [] and empty_status["status"] == "empty"


def test_errors_are_readable(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "count_faces", lambda b: 0)
    with pytest.raises(gp.GeminiError, match="rate limit"):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=FakeSession(ANSWER, 429))
    with pytest.raises(gp.GeminiError, match="not valid JSON"):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=FakeSession("{oops"))
    assert not list(tmp_path.glob("*.json"))   # failures are not cached


def test_retired_model_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "count_faces", lambda b: 0)

    class Retired(FakeSession):
        def post(self, url, **kw):
            if gp.DEFAULT_MODEL in url:
                self.calls.append({"url": url})
                return FakeResp(404, {"error": {"message": "gone"}})
            return super().post(url, **kw)

    s = Retired(ANSWER, model_version="gemini-flash-x")
    r = gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=s,
                      model=gp.DEFAULT_MODEL)
    assert gp.FALLBACK_MODEL in s.calls[-1]["url"] and r.model_version == "gemini:gemini-flash-x"


def test_network_problems_become_readable_errors(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(gp, "count_faces", lambda b: 0)

    class Boom(FakeSession):
        def __init__(self, exc):
            super().__init__(ANSWER)
            self.exc = exc

        def post(self, url, **kw):
            raise self.exc

    with pytest.raises(gp.GeminiError, match="didn't answer"):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path,
                      session=Boom(requests.exceptions.ReadTimeout()))
    with pytest.raises(gp.GeminiError, match="Couldn't reach"):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path,
                      session=Boom(requests.exceptions.ConnectionError()))
    with pytest.raises(gp.GeminiError, match="server error"):
        gp.read_plate(_jpeg(), api_key="K", classes=CLASSES, cache_dir=tmp_path, session=FakeSession(ANSWER, 503))
