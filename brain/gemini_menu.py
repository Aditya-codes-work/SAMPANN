"""Benchmark: the menu engine against Gemini on the same SYNTHETIC inputs, scored by the same checks.

    export GEMINI_API_KEY=...        # Windows: set GEMINI_API_KEY=...   (or .streamlit/secrets.toml)
    python gemini_menu.py --data data/synthetic/SYNTHETIC_v3_seed7 --start 2026-11-23
    python gemini_menu.py --data ... --start 2026-11-23 --offline      # cached answers only

What goes to Gemini: a summary of the SYNTHETIC history (per dish: grams wasted and served per
diner, times served), the menu slots, the rules, the allowed dish list, the forecast headcount and
the last 28 days of synthetic campus plate waste. Never the caterer's data or anything real.
Free-tier inputs may be used by Google to improve its products.

Both columns are scored the same way, independent of either method:
    - rule violations (menu_engine.check_rules), including dishes not on the allowed list
    - expected waste of the menu in the simulator (the generator's hidden truth)
    - plate waste forecast WAPE on the held-out synthetic week
Agreement with an LLM is not ground truth; this shows how a general model does on a constrained task.

Settings: model pinned (GEMINI_MODEL to override), temperature 0, fixed seed, JSON output against a
schema. Every answer is cached in cache/gemini_menu/ by a hash of (prompt, model), so the demo works
offline and gives the same numbers. The key is never written to disk or logged.
"""
import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

import menu_engine
import menu_sim
import models
from features import HEAD_NUMS, headcount_features
from synth_generate import Simulator
from utils import OUT_ROOT, load_config, resolve, wape

DEFAULT_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-flash-latest"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CACHE_DIR = resolve("cache/gemini_menu")
PROMPT_VERSION = "menu_v1"
MEALS = menu_engine.MEALS

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "menu": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "date": {"type": "STRING"}, "meal": {"type": "STRING", "enum": MEALS},
            "dishes": {"type": "ARRAY", "items": {"type": "STRING"}}}, "required": ["date", "meal", "dishes"]}},
        "plate_waste_forecast": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "date": {"type": "STRING"}, "meal": {"type": "STRING", "enum": MEALS},
            "plate_waste_kg": {"type": "NUMBER"}}, "required": ["date", "meal", "plate_waste_kg"]}},
    },
    "required": ["menu", "plate_waste_forecast"],
}


class GeminiError(RuntimeError):
    pass


def get_api_key(explicit=None):
    return explicit or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None


def get_model():
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


# ---------------------------------------------------------------- the shared inputs
def build_inputs(data_dir, start, cfg=None, d=None):
    cfg = cfg or load_config()
    d = d or menu_engine.load(data_dir, cfg)
    if not d["synthetic"]:
        raise SystemExit("The Gemini benchmark runs on SYNTHETIC data only.")
    dates = pd.date_range(start, periods=7).strftime("%Y-%m-%d").tolist()
    prod, _ = menu_engine.history(d, start)
    scores = menu_engine.dish_scores(d, start, cfg)
    pattern, staples = menu_engine.slot_pattern(prod, cfg, start)
    fc = menu_engine.headcount_forecast(d, dates, cfg)
    campus = pd.read_csv(resolve(data_dir) / "campus_meals.csv")
    recent = campus[(campus["date"] < start) &
                    (campus["date"] >= (pd.Timestamp(start) - pd.Timedelta(days=28)).strftime("%Y-%m-%d"))]
    return {"d": d, "dates": dates, "scores": scores, "pattern": pattern, "staples": staples, "forecast": fc,
            "recent": recent[["date", "meal", "plate_waste_kg", "term", "special_day"]].fillna(""),
            "calendar": d["calendar"].set_index("date").loc[dates, ["term", "special_day"]].reset_index()}


def prompt_text(inp, cfg):
    e = cfg["menu_engine"]
    sc = inp["scores"].copy()
    sc["waste_g"] = (1000 * sc["waste_ph"]).round(2)
    sc["served_g"] = (1000 * sc["served_ph"]).round(1)
    dishes = sc[["meal", "category", "dish", "waste_g", "served_g", "times_served"]].sort_values(["meal", "category", "dish"])
    slots = []
    for (meal, wd), cats in sorted(inp["pattern"].items()):
        slots.append(f"{wd} {meal}: " + ", ".join(f"{k} x {c}" for c, k in sorted(cats.items())))
    fc = inp["forecast"][["date", "meal", "head_p50"]].round(0)
    return f"""You are planning the menu of a large university mess (13 halls, one shared menu) for 7 days.
All numbers below are from a SYNTHETIC simulation, not a real mess.

Goal: choose dishes that minimise expected food waste (plate waste + leftover in the pots) while
keeping meals popular. Also forecast the campus plate waste (kg) for each meal of the 7 days.

Days: {", ".join(inp["dates"])}
Calendar for those days (term state, special day):
{inp["calendar"].to_csv(index=False)}
Staples served every day (always include them): {json.dumps(inp["staples"])}

Menu slots per weekday and meal (category x number of dishes, besides the staples):
{chr(10).join(slots)}

Hard rules:
1. Use only dish names from the allowed list below, spelled exactly, at the meal they are listed for.
2. Fill every slot with dishes of that category.
3. The same dish at most once in any {e['repeat_window_days']} days at the same meal (staples excepted).
4. No dish on two days in a row (staples excepted).
5. Lunch and dinner each have at least one protein dish ({", ".join(e['protein_categories'])}).
6. On a festival day, lunch and dinner each have a sweet.

Allowed dishes with their history: waste_g = grams wasted per diner when served, served_g = grams
eaten per diner, times_served = how often it was served before:
{dishes.to_csv(index=False)}
Forecast headcount (diners per meal, campus):
{fc.to_csv(index=False)}
Campus plate waste in the last 28 days (kg per meal):
{inp["recent"].to_csv(index=False)}
Return JSON only, matching the schema: every day and meal in "menu" with the full dish list
(staples included), and every day and meal in "plate_waste_forecast"."""


# ---------------------------------------------------------------- the call (cached)
def cache_key(prompt, model):
    return hashlib.sha256(f"{PROMPT_VERSION}|{model}|{prompt}".encode()).hexdigest()[:24]


def ask(prompt, key=None, offline=False, model=None, timeout=120):
    model = model or get_model()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{cache_key(prompt, model)}.json"
    if path.exists():
        hit = json.loads(path.read_text())
        return hit["answer"], hit["model_version"], True
    if offline:
        raise GeminiError("No cached Gemini answer for this week and offline mode is on.")
    key = get_api_key(key)
    if not key:
        raise GeminiError("No Gemini key: set GEMINI_API_KEY or add it to .streamlit/secrets.toml.")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "seed": 0, "responseMimeType": "application/json",
                                 "responseSchema": SCHEMA}}
    for m in [model, FALLBACK_MODEL]:
        req = urllib.request.Request(API_URL.format(model=m), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 404 and m != FALLBACK_MODEL:
                continue
            raise GeminiError(f"Gemini returned HTTP {e.code}: {e.read()[:300]!r}") from None
    try:
        text = out["candidates"][0]["content"]["parts"][0]["text"]
        answer = json.loads(text)
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        raise GeminiError(f"Gemini answer could not be read: {exc}") from None
    version = "gemini:" + out.get("modelVersion", m)
    path.write_text(json.dumps({"prompt_version": PROMPT_VERSION, "model_version": version,
                                "answer": answer}, indent=1))
    return answer, version, False


def parse_menu(answer, dates):
    rows = []
    for item in answer.get("menu", []):
        if item.get("date") in dates and item.get("meal") in MEALS:
            for dish in dict.fromkeys(str(x).strip() for x in item.get("dishes", [])):
                rows.append({"date": item["date"], "meal": item["meal"], "dish": dish})
    return pd.DataFrame(rows, columns=["date", "meal", "dish"])


def our_forecast(data_dir, start, dates):
    """Plate waste forecast from the brain's own campus forecaster (ridge on lag features)."""
    campus = pd.read_csv(resolve(data_dir) / "campus_meals.csv")
    campus["weekday"] = pd.to_datetime(campus["date"]).dt.day_name()
    campus["special_day"] = campus["term"]
    known = campus[campus["date"] < start].copy()
    fut = campus[campus["date"].isin(dates)].copy()
    fut["plate_waste_kg"] = np.nan
    both = pd.concat([known, fut], ignore_index=True)[["date", "meal", "weekday", "special_day", "plate_waste_kg"]]
    hf = headcount_features(both, col="plate_waste_kg")
    train = hf[hf["target"].notna()]
    m = models.make("ridge", "headcount", ["meal", "weekday", "special_day"], HEAD_NUMS).fit(train, train["target"])
    test = hf[hf["date"].isin(dates)]
    # multi-day horizon: lag features of later days are filled step by step with our own forecast
    preds = []
    for date in dates:
        rows = hf[hf["date"] == date]
        p = m.predict(rows)
        preds.append(pd.DataFrame({"date": date, "meal": rows["meal"].values, "plate_waste_kg": p}))
        both.loc[(both["date"] == date), "plate_waste_kg"] = both.loc[both["date"] == date, "meal"].map(
            dict(zip(rows["meal"], p))).values
        hf = headcount_features(both, col="plate_waste_kg")
    del test
    return pd.concat(preds, ignore_index=True)


def compare(data_dir, start, key=None, offline=False, cfg=None):
    """Runs both methods on the same inputs and scores them. Returns (table, details)."""
    cfg = cfg or load_config()
    inp = build_inputs(data_dir, start, cfg)
    d, dates = inp["d"], inp["dates"]
    prompt = prompt_text(inp, cfg)
    answer, version, cached = ask(prompt, key, offline)
    g_menu = parse_menu(answer, dates)
    our_menu, rep = menu_engine.plan(data_dir, start, 7, d=d, cfg=cfg, write=False)
    sim = Simulator.from_folder(data_dir)
    allowed = set(inp["scores"]["dish"])
    campus = pd.read_csv(resolve(data_dir) / "campus_meals.csv")
    actual = campus[campus["date"].isin(dates)][["date", "meal", "plate_waste_kg"]]
    g_fc = pd.DataFrame(answer.get("plate_waste_forecast", []), columns=["date", "meal", "plate_waste_kg"])
    o_fc = our_forecast(data_dir, start, dates)

    def score(menu, fc, name):
        menu = menu.assign(staple=[dish in inp["staples"].get(meal, []) for dish, meal in zip(menu["dish"], menu["meal"])])
        v = menu_engine.check_rules(menu, cfg, d, start, allowed=allowed)
        known = menu[menu["dish"].isin(allowed)]
        missing = len({(dt, m) for dt in dates for m in MEALS} - set(zip(menu["date"], menu["meal"])))
        waste, _ = menu_sim.sim_score(sim, known) if len(known) else (np.nan, 0)
        f = actual.merge(fc, on=["date", "meal"], how="left", suffixes=("", "_pred"))
        return {"method": name, "rule_violations": int(sum(v.values())), "dishes_not_on_allowed_list": v.get("not_on_allowed_list", 0),
                "meals_missing": missing, "expected_waste_kg_in_simulator": round(waste, 1),
                "plate_waste_forecast_wape": round(wape(f["plate_waste_kg"], f["plate_waste_kg_pred"].fillna(0)), 3),
                **{f"rule_{k}": val for k, val in v.items()}}

    table = pd.DataFrame([score(our_menu[["date", "meal", "dish"]], o_fc, "SAMPANN engine"),
                          score(g_menu, g_fc, version)]).fillna(0)
    out = OUT_ROOT / "outputs" / resolve(data_dir).name / "gemini_compare"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"compare_{start}.csv", index=False)
    g_menu.to_csv(out / f"gemini_menu_{start}.csv", index=False)
    return table, {"gemini_menu": g_menu, "our_menu": our_menu, "gemini_forecast": g_fc, "our_forecast": o_fc,
                   "actual": actual, "model_version": version, "cached": cached, "prompt": prompt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/SYNTHETIC_v3_seed7")
    ap.add_argument("--start", default="2026-11-23", help="a week that has synthetic actuals, for scoring")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    table, det = compare(args.data, args.start, offline=args.offline)
    print(("cached " if det["cached"] else "") + det["model_version"])
    print(table.T.to_string())


if __name__ == "__main__":
    main()
