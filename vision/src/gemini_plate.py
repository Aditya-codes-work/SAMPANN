"""Optional second opinion: ask Gemini for per-class leftovers on an after photo.

Gemini is a benchmark, not ground truth and not part of the brain. Its rows use the same
columns as plate_signal.csv but go to plate_signal_gemini.csv, never into the brain's file.

Rules this file enforces:
- API key from the GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable, or passed in by
  the app from Streamlit secrets. It is never written to disk or logged.
- One fixed prompt (PROMPT_VERSION), temperature 0, fixed seed, JSON output against a schema
  whose class list is classes.yaml's emitted_classes.
- Every answer is cached in vision/cache/gemini/ by a hash of (image, prompt, model). A cached
  photo never goes to the network again, so the demo works offline and gives the same numbers.
- Only the photo is sent. It is re-encoded first (EXIF and GPS dropped, longest side 1024 px),
  and refused if OpenCV finds a face. No register data, no caterer data, no names.
  Free-tier inputs may be used by Google to improve its products.

    export GEMINI_API_KEY=...      # Windows: set GEMINI_API_KEY=...
    python src/gemini_plate.py --photos samples --out outputs/gemini --date 2026-11-27 --meal lunch
    python src/gemini_plate.py --photos samples --out outputs/gemini --offline   # cache only
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from common import MODULE_DIR, list_images, load_classes, parse_photo_name
from leftover_signal import SIGNAL_COLUMNS, STATUS_COLUMNS, write_csv

# Pinned so results are repeatable. Override with GEMINI_MODEL if Google retires it.
DEFAULT_MODEL = "gemini-2.5-flash"
# Tried once if the pinned model returns 404 (retired). Google keeps this alias on its current Flash.
FALLBACK_MODEL = "gemini-flash-latest"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CACHE_DIR = MODULE_DIR / "cache" / "gemini"
MAX_SIDE = 1024
TIMEOUT_S = int(os.environ.get("GEMINI_TIMEOUT", "150"))   # newer Flash models think before answering
PROMPT_VERSION = "plate_v1"

PROMPT = """You are measuring food left over on a plate after a meal in an Indian hostel mess.
The photo shows one plate or thali after eating.

For each food class below that is still visible on the plate, estimate:
- area_frac: the fraction of the plate's area (0 to 1) covered by that leftover food
- leftover_level: 0 none, 1 a little, 2 about half a normal serving, 3 most of a serving
- confidence: 0 to 1, how sure you are

Classes (use exactly these names, nothing else):
- rice: plain or flavoured rice, pulao, biryani rice
- flatbread: roti, chapati, paratha, puri, naan
- dal_legume: dal, rajma, chole, sambar, kadhi
- sabzi: any vegetable dish, dry or with gravy, paneer dishes
- curd: dahi, raita
- other: any other food (sweets, salad, egg, papad, pickle)

Leave out classes that are not visible. If the plate is empty, return an empty items list.
Do not count the plate, bowls, cutlery or stains as food.
Set plate_visible to false if no plate is in the photo, and people_visible to true if any
person, face or hand is visible."""


def response_schema(classes: list[str]) -> dict:
    return {
        "type": "OBJECT",
        "properties": {
            "plate_visible": {"type": "BOOLEAN"},
            "people_visible": {"type": "BOOLEAN"},
            "items": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "cls": {"type": "STRING", "enum": list(classes)},
                        "area_frac": {"type": "NUMBER"},
                        "leftover_level": {"type": "INTEGER"},
                        "confidence": {"type": "NUMBER"},
                    },
                    "required": ["cls", "area_frac", "leftover_level", "confidence"],
                },
            },
        },
        "required": ["plate_visible", "people_visible", "items"],
    }


class GeminiError(RuntimeError):
    pass


class PrivacyError(GeminiError):
    pass


@dataclass
class GeminiReading:
    items: list[dict]                 # validated: cls, area_frac, leftover_level, confidence
    plate_visible: bool
    people_visible: bool
    model_version: str                # "gemini:<model version Google reports>"
    cached: bool
    warnings: list[str] = field(default_factory=list)


def get_api_key(explicit: str | None = None) -> str | None:
    return explicit or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None


def get_model() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def prepare_image(data: bytes) -> bytes:
    """Re-encode as JPEG: fixes rotation, drops EXIF/GPS, caps the size. Same input -> same bytes."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def count_faces(jpeg: bytes) -> int | None:
    """Faces OpenCV's frontal-face detector finds, or None if OpenCV isn't installed."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if not hasattr(cv2, "CascadeClassifier"):   # OpenCV 5 moved it out of the main package
        return None
    arr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        return 0
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if det.empty():
        return None
    return len(det.detectMultiScale(arr, scaleFactor=1.1, minNeighbors=10, minSize=(40, 40)))


def cache_key(jpeg: bytes, model: str) -> str:
    h = hashlib.sha256()
    for part in (jpeg, PROMPT.encode(), PROMPT_VERSION.encode(), model.encode()):
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()[:32]


def validate(payload: dict, classes: list[str]) -> tuple[list[dict], list[str]]:
    """Keep only well-formed items; clamp ranges; merge repeats of a class."""
    warnings, merged = [], {}
    for it in payload.get("items") or []:
        c = it.get("cls")
        if c not in classes:
            warnings.append(f"dropped unknown class {c!r}")
            continue
        try:
            a = float(it.get("area_frac", 0))
            lv = int(round(float(it.get("leftover_level", 0))))
            cf = float(it.get("confidence", 0))
        except (TypeError, ValueError):
            warnings.append(f"dropped malformed item for {c}")
            continue
        if not (0 <= a <= 1) or not (0 <= lv <= 3) or not (0 <= cf <= 1):
            warnings.append(f"clamped out-of-range values for {c}")
        a, lv, cf = min(max(a, 0.0), 1.0), min(max(lv, 0), 3), min(max(cf, 0.0), 1.0)
        if c in merged:
            warnings.append(f"merged repeated class {c}")
            m = merged[c]
            m["area_frac"] = min(1.0, m["area_frac"] + a)
            m["leftover_level"] = max(m["leftover_level"], lv)
            m["confidence"] = max(m["confidence"], cf)
        else:
            merged[c] = {"cls": c, "area_frac": a, "leftover_level": lv, "confidence": cf}
    items = [m for m in merged.values() if m["area_frac"] > 0]
    total = sum(m["area_frac"] for m in items)
    if total > 1.0:
        warnings.append(f"areas summed to {total:.2f} > 1, scaled down")
        for m in items:
            m["area_frac"] /= total
    return sorted(items, key=lambda m: classes.index(m["cls"])), warnings


def _post(jpeg: bytes, model: str, api_key: str, classes: list[str], session=None) -> dict:
    import requests

    body = {
        "contents": [{"role": "user", "parts": [
            {"text": PROMPT},
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}},
        ]}],
        "generationConfig": {
            "temperature": 0,
            "seed": 0,
            "responseMimeType": "application/json",
            "responseSchema": response_schema(classes),
        },
    }
    http = session or requests
    # key in a header, not the URL, so it doesn't end up in proxy or error logs
    try:
        r = http.post(API_URL.format(model=model), json=body, timeout=TIMEOUT_S,
                      headers={"x-goog-api-key": api_key, "Content-Type": "application/json"})
    except requests.exceptions.Timeout:
        raise GeminiError(f"Gemini didn't answer within {TIMEOUT_S} s. Try one photo, or again in a minute.")
    except requests.exceptions.RequestException as e:
        raise GeminiError(f"Couldn't reach Gemini ({type(e).__name__}). Check the internet connection.")

    def _msg() -> str:
        try:
            return str(r.json().get("error", {}).get("message", ""))[:300]
        except ValueError:
            return r.text[:300]

    if r.status_code == 429:
        raise GeminiError("Gemini free-tier rate limit hit (429). Wait a minute or use cached results.")
    if r.status_code == 404:
        raise GeminiError(f"Model {model!r} not found (404). Set GEMINI_MODEL to a current Flash model.")
    if r.status_code in (400, 401, 403):
        raise GeminiError(f"Gemini refused the request ({r.status_code}): {_msg()}")
    if r.status_code >= 500:
        raise GeminiError(f"Gemini server error ({r.status_code}), often 'model overloaded'. Try again in a minute. "
                          f"{_msg()}")
    if r.status_code != 200:
        raise GeminiError(f"Unexpected answer from Gemini ({r.status_code}): {_msg()}")
    try:
        return r.json()
    except ValueError:
        raise GeminiError("Gemini's reply was not JSON")


def _parse(resp: dict) -> tuple[dict, str]:
    try:
        text = resp["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        reason = (resp.get("candidates") or [{}])[0].get("finishReason") or resp.get("promptFeedback")
        raise GeminiError(f"Gemini returned no answer ({reason})")
    try:
        return json.loads(text), resp.get("modelVersion", "")
    except json.JSONDecodeError:
        raise GeminiError("Gemini's answer was not valid JSON")


def read_plate(image: bytes, api_key: str | None = None, classes: list[str] | None = None,
               offline: bool = False, cache_dir: Path = CACHE_DIR, model: str | None = None,
               allow_unchecked_faces: bool = False, session=None) -> GeminiReading:
    """One photo -> GeminiReading. Uses the cache first; network only if not cached and not offline."""
    classes = classes or load_classes()["emitted_classes"]
    model = model or get_model()
    jpeg = prepare_image(image)
    key = cache_key(jpeg, model)
    path = Path(cache_dir) / f"{key}.json"

    if path.exists():
        rec = json.loads(path.read_text())
        items, warns = validate(rec["parsed"], classes)
        return GeminiReading(items, bool(rec["parsed"].get("plate_visible", True)),
                             bool(rec["parsed"].get("people_visible", False)),
                             rec["model_version"], True, warns)
    if offline:
        raise GeminiError("not in the Gemini cache and offline mode is on")
    api_key = get_api_key(api_key)
    if not api_key:
        raise GeminiError("no Gemini API key (set GEMINI_API_KEY or add it to .streamlit/secrets.toml)")

    faces = count_faces(jpeg)
    if faces:
        raise PrivacyError(f"{faces} face(s) found in the photo; it was not sent to Gemini")
    if faces is None and not allow_unchecked_faces:
        raise PrivacyError("OpenCV's face detector isn't available, so the photo can't be checked for faces; "
                           "not sent (install opencv-python-headless<5, or confirm there are no people)")

    try:
        resp = _post(jpeg, model, api_key, classes, session)
    except GeminiError as e:
        if "(404)" not in str(e) or model == FALLBACK_MODEL:
            raise
        resp = _post(jpeg, FALLBACK_MODEL, api_key, classes, session)
    parsed, mv = _parse(resp)
    items, warns = validate(parsed, classes)
    model_version = f"gemini:{mv or model}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "model": model, "model_version": model_version, "prompt_version": PROMPT_VERSION,
        "temperature": 0, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "image_sha256": hashlib.sha256(jpeg).hexdigest(), "parsed": parsed,
    }, indent=2))
    return GeminiReading(items, bool(parsed.get("plate_visible", True)),
                         bool(parsed.get("people_visible", False)), model_version, False, warns)


def to_signal_rows(reading: GeminiReading, date: str, meal: str, photo_id: str) -> tuple[dict, list[dict]]:
    """Same columns as plate_signal.csv / photo_status.csv. leftover_share sums to 1 per photo."""
    base = {"date": date, "meal": meal, "photo_id": photo_id}
    total = sum(it["area_frac"] for it in reading.items)
    status = {**base, "status": "ok" if total > 0 else "empty", "scale_ref": "thali",
              "n_classes": len(reading.items), "model_version": reading.model_version}
    rows = [{**base, "cls": it["cls"], "area_frac": round(it["area_frac"], 6),
             "leftover_level": it["leftover_level"], "leftover_share": round(it["area_frac"] / total, 6),
             "conf": round(it["confidence"], 4), "model_version": reading.model_version}
            for it in reading.items] if total > 0 else []
    return status, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/gemini"))
    ap.add_argument("--date", default=None, help="date for photos whose names can't be read")
    ap.add_argument("--meal", default=None, help="meal for photos whose names can't be read")
    ap.add_argument("--offline", action="store_true", help="use cached answers only, never call the API")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between API calls (free-tier limit)")
    args = ap.parse_args()

    classes = load_classes()["emitted_classes"]
    status_rows, signal_rows = [], []
    for p in list_images(args.photos):
        info = parse_photo_name(p.stem) or {"date": args.date or "", "meal": args.meal or ""}
        try:
            r = read_plate(p.read_bytes(), classes=classes, offline=args.offline)
        except GeminiError as e:
            print(f"WARNING {p.name}: {e}", file=sys.stderr)
            status_rows.append({"date": info["date"], "meal": info["meal"], "photo_id": p.stem, "status": "failed",
                                "scale_ref": "", "n_classes": 0, "model_version": f"gemini:{get_model()}"})
            continue
        for w in r.warnings:
            print(f"WARNING {p.name}: {w}", file=sys.stderr)
        s, rows = to_signal_rows(r, info["date"], info["meal"], p.stem)
        status_rows.append(s)
        signal_rows.extend(rows)
        print(f"{p.name}: {len(rows)} classes ({'cache' if r.cached else 'api'})")
        if not r.cached and args.sleep:
            time.sleep(args.sleep)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "plate_signal_gemini.csv", SIGNAL_COLUMNS, signal_rows, append=False)
    write_csv(args.out / "photo_status_gemini.csv", STATUS_COLUMNS, status_rows, append=False)
    print(f"{len(status_rows)} photos -> {args.out}/plate_signal_gemini.csv")


if __name__ == "__main__":
    main()
