# Gemini answer cache

One JSON file per (photo, prompt version, model), named by hash. Written by
`src/gemini_plate.py` the first time a photo is sent; after that the photo is read from here
and never sent again, so the comparison works offline and gives the same numbers every run.

Commit the JSON files for the demo sample photos so the demo machine works with no key and
no network. They hold only Gemini's answer, never the API key. Delete a file to re-ask.
