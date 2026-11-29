# Sample photos for the Plate scan tab

The Plate scan tab lists every .jpg / .png / .webp here under "Sample photos".

- `SYNTHETIC_plate_*.png` are drawn shapes, not food. They only check the pipeline runs
  offline. Don't show their numbers as results, and don't bother sending them to Gemini.
- For the demo, add 3-5 real after-plate photos: either from the Roboflow dataset the model
  was trained on (pick photos from the test split, and different original photos, not
  augmented copies of one), or your own photos of a plate after eating.
- No people, faces, hands with rings, ID cards or names in any photo. Gemini's free tier may
  use inputs to improve Google's products.
- Name them `YYYY-MM-DD_meal_ID_after.jpg` if you want the date and meal read from the name.

After the photos are here, run the tab once with a Gemini key so the answers land in
`vision/cache/gemini/`, then commit those JSON files. The demo then works with no network.
