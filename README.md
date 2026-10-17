# SAMPANN

Food waste planning for our hostel mess. Two loops:
- daily: for tomorrow's fixed menu and expected headcount, how many kg of each dish to cook
- monthly: a draft of next month's menu with fewer high-waste dishes, which the mess staff edit

The brain learns from the mess registers (cooked kg and pot leftovers per dish, plates counted
and bin kg per meal). Vision reads after-plate photos and says which food is left on plates,
which splits the bin kg across dishes.

```
GUIDE.md            step-by-step guide for everything (start here)
app.py              streamlit app: daily plan, menu draft, waste insights, photos, logging
classes.yaml        food classes used by vision and brain
brain/              forecasts, quantity plan, bin split, flags, menu generator
vision/             segmentation model, labelling tools, after-photo leftover signal
templates/          empty CSVs with the right columns for the mess data
requirements_app.txt
```

## Setup (short version, details in GUIDE.md)

```
python -m venv .venv
.venv\Scripts\activate                       # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements_app.txt
python -m pip install -r vision/requirements.txt   # only for the photo parts
cd brain && python -m pytest tests && cd ..
cd vision && python -m pytest tests && cd ..
python -m streamlit run app.py
```

## Status

Code BUILT with tests (brain 24, vision 62). Every number so far comes from SYNTHETIC data or
toy images; anything synthetic has SYNTHETIC in its name. Real results need the six months of
registers (brain) and labelled mess photos (vision).
