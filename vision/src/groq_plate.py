"""Optional second opinion through Groq (free tier, fast open vision models).

Same job, prompt, privacy checks, cache and output columns as gemini_plate.py; only the
service differs. Groq rows go to plate_signal_groq.csv, never into the brain's file.

- Key: GROQ_API_KEY in .streamlit/secrets.toml or the environment. Never written to disk.
- Model: GROQ_MODEL (default below). Groq retires models often: if you get a 404 or
  "model_decommissioned", put a current vision model from console.groq.com/docs/vision in
  GROQ_MODEL.
- temperature 0, fixed seed, JSON mode, reasoning switched off for speed where the model
  allows it. Cached by hash of (image, prompt, model) in vision/cache/groq/.

    python src/groq_plate.py --photos samples --out outputs/groq --date 2026-11-28 --meal lunch
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from common import MODULE_DIR, list_images, load_classes, parse_photo_name
from gemini_plate import (PROMPT, PROMPT_VERSION, GeminiError, GeminiReading, PrivacyError, count_faces,
                          prepare_image, to_signal_rows, validate)
from leftover_signal import SIGNAL_COLUMNS, STATUS_COLUMNS, write_csv

DEFAULT_MODEL = "qwen/qwen3.8-27b"     # multimodal, on the free plan as of Nov 2026
API_URL = "https://api.groq.com/openai/v1/chat/completions"
CACHE_DIR = MODULE_DIR / "cache" / "groq"
TIMEOUT_S = int(os.environ.get("GROQ_TIMEOUT", "60"))

LLMError = GeminiError        # same error types, so the app handles both services alike
PlateReading = GeminiReading

JSON_FORMAT = """

Answer with one JSON object only, no other text, in exactly this shape:
{"plate_visible": true, "people_visible": false,
 "items": [{"cls": "rice", "area_frac": 0.10, "leftover_level": 2, "confidence": 0.8}]}
cls must be one of: {classes}."""


def get_api_key(explicit: str | None = None) -> str | None:
    return explicit or os.environ.get("GROQ_API_KEY") or None


def get_model() -> str:
    return os.environ.get("GROQ_MODEL", DEFAULT_MODEL)


def prompt_for(classes: list[str]) -> str:
    return PROMPT + JSON_FORMAT.replace("{classes}", ", ".join(classes))


def cache_key(jpeg: bytes, model: str, prompt: str) -> str:
    h = hashlib.sha256()
    for part in (jpeg, prompt.encode(), PROMPT_VERSION.encode(), model.encode()):
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()[:32]


def extract_json(text: str) -> dict:
    """Model text -> dict. Tolerates <think> blocks and ```json fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError("Groq's answer was not valid JSON")


def _post(jpeg: bytes, model: str, api_key: str, prompt: str, session=None, reasoning_off: bool = True) -> dict:
    import requests

    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
        ]}],
        "temperature": 0,
        "seed": 0,
        "max_completion_tokens": 1024,
        "response_format": {"type": "json_object"},
    }
    if reasoning_off:
        body["reasoning_effort"] = "none"
    http = session or requests
    try:
        r = http.post(API_URL, json=body, timeout=TIMEOUT_S,
                      headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    except requests.exceptions.Timeout:
        raise LLMError(f"Groq didn't answer within {TIMEOUT_S} s. Try again in a minute.")
    except requests.exceptions.RequestException as e:
        raise LLMError(f"Couldn't reach Groq ({type(e).__name__}). Check the internet connection.")

    def _msg() -> str:
        try:
            return str(r.json().get("error", {}).get("message", ""))[:300]
        except ValueError:
            return r.text[:300]

    if r.status_code == 400 and reasoning_off and "reasoning" in _msg().lower():
        # this model doesn't take reasoning_effort: ask again without it
        return _post(jpeg, model, api_key, prompt, session, reasoning_off=False)
    if r.status_code == 429:
        raise LLMError("Groq free-tier limit hit (429). Wait a minute, or scan fewer photos at once.")
    if r.status_code == 404 or "decommission" in _msg().lower():
        raise LLMError(f"Groq model {model!r} not available. Put a current vision model in GROQ_MODEL. {_msg()}")
    if r.status_code in (400, 401, 403, 413):
        raise LLMError(f"Groq refused the request ({r.status_code}): {_msg()}")
    if r.status_code >= 500:
        raise LLMError(f"Groq server error ({r.status_code}). Try again in a minute. {_msg()}")
    if r.status_code != 200:
        raise LLMError(f"Unexpected answer from Groq ({r.status_code}): {_msg()}")
    try:
        return r.json()
    except ValueError:
        raise LLMError("Groq's reply was not JSON")


def read_plate(image: bytes, api_key: str | None = None, classes: list[str] | None = None,
               offline: bool = False, cache_dir: Path = CACHE_DIR, model: str | None = None,
               allow_unchecked_faces: bool = False, session=None) -> PlateReading:
    """One photo -> PlateReading. Cache first; network only if not cached and not offline."""
    classes = classes or load_classes()["emitted_classes"]
    model = model or get_model()
    prompt = prompt_for(classes)
    jpeg = prepare_image(image)
    path = Path(cache_dir) / f"{cache_key(jpeg, model, prompt)}.json"

    if path.exists():
        rec = json.loads(path.read_text())
        items, warns = validate(rec["parsed"], classes)
        return PlateReading(items, bool(rec["parsed"].get("plate_visible", True)),
                            bool(rec["parsed"].get("people_visible", False)), rec["model_version"], True, warns)
    if offline:
        raise LLMError("not in the Groq cache and offline mode is on")
    api_key = get_api_key(api_key)
    if not api_key:
        raise LLMError("no Groq API key (add GROQ_API_KEY to .streamlit/secrets.toml)")

    faces = count_faces(jpeg)
    if faces:
        raise PrivacyError(f"{faces} face(s) found in the photo; it was not sent to Groq")
    if faces is None and not allow_unchecked_faces:
        raise PrivacyError("OpenCV's face detector isn't available, so the photo can't be checked for faces; not sent")

    resp = _post(jpeg, model, api_key, prompt, session)
    try:
        text = resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise LLMError("Groq returned no answer")
    parsed = extract_json(text)
    items, warns = validate(parsed, classes)
    model_version = f"groq:{resp.get('model') or model}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "model": model, "model_version": model_version, "prompt_version": PROMPT_VERSION,
        "temperature": 0, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "image_sha256": hashlib.sha256(jpeg).hexdigest(), "parsed": parsed,
    }, indent=2))
    return PlateReading(items, bool(parsed.get("plate_visible", True)),
                        bool(parsed.get("people_visible", False)), model_version, False, warns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/groq"))
    ap.add_argument("--date", default=None)
    ap.add_argument("--meal", default=None)
    ap.add_argument("--offline", action="store_true", help="use cached answers only")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between API calls (free-tier limit)")
    args = ap.parse_args()

    classes = load_classes()["emitted_classes"]
    status_rows, signal_rows = [], []
    for p in list_images(args.photos):
        info = parse_photo_name(p.stem) or {"date": args.date or "", "meal": args.meal or ""}
        try:
            r = read_plate(p.read_bytes(), classes=classes, offline=args.offline)
        except LLMError as e:
            print(f"WARNING {p.name}: {e}", file=sys.stderr)
            status_rows.append({"date": info["date"], "meal": info["meal"], "photo_id": p.stem, "status": "failed",
                                "scale_ref": "", "n_classes": 0, "model_version": f"groq:{get_model()}"})
            continue
        s, rows = to_signal_rows(r, info["date"], info["meal"], p.stem)
        status_rows.append(s)
        signal_rows.extend(rows)
        print(f"{p.name}: {len(rows)} classes ({'cache' if r.cached else 'api'})")
        if not r.cached and args.sleep:
            time.sleep(args.sleep)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "plate_signal_groq.csv", SIGNAL_COLUMNS, signal_rows, append=False)
    write_csv(args.out / "photo_status_groq.csv", STATUS_COLUMNS, status_rows, append=False)
    print(f"{len(status_rows)} photos -> {args.out}/plate_signal_groq.csv")


if __name__ == "__main__":
    main()
