# SAMPANN dashboard

```
python -m streamlit run app.py
```

Home screen with four sections:

| Section | What it shows | Reads |
|---|---|---|
| Data & trends | campus waste Apr to Sep 2026, weekday pattern, 7-day forecast, leftovers by food, hostels | brain/data/campus, brain/outputs/campus |
| Plate scan | photos read by our model next to Groq or Gemini, both drawn on a steel thali; meal summary of recorded plates | vision/samples, vision/weights, vision/cache |
| Menu making | week or month menu card, rules, cooking kg per hostel, headcount box per hostel, committee review | brain/data/synthetic/SYNTHETIC_v3_seed7 |
| Log today | per-hostel diners and bin kg, per-dish cooked and pot leftover kg; save re-plans the next 7 days | same folder |

## Setup on a new laptop (once)
1. `python -m pip install -r requirements_app.txt` (Streamlit 1.50 or newer)
2. Menu and logging data: `cd brain` then `python run_v3.py --quick` (about 8 minutes), then `cd ..`
3. Campus data: the six monthly xlsx files in brain/data/mess_raw, then `cd brain`,
   `python convert_mess.py`, `python waste_model.py` (skip if brain/data/campus already has its files)
4. Plate model: copy best.pt into vision/weights/. Keys: .streamlit/secrets.toml (GROQ_API_KEY).

## Before presenting
- Open each page once (the first plate scan loads the model, 20 to 60 s).
- Scan the demo photos once with the LLM on, so the answers are saved for offline use.
- Log today changes the demo data. "Rehearsal tools" on that page undoes every logged entry.

## Files
- app.py: header, navigation, home screen
- dashboard/theme.py: colours, fonts, stylesheet; dashboard/thali.py: the drawn plate
- dashboard/hostels.py: hostel letters (change them here only)
- dashboard/page_*.py: one file per section
- .streamlit/config.toml: theme colours
- ui_plate_scan.py and ui_menu_engine.py are no longer used by the app and can be deleted.
