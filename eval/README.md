# Evaluation Set

Place your evaluation images (ignored by git) in `eval/images/` and your labeled queries in `eval/queries.json`.

Format of `eval/queries.json`:

```json
[
  {
    "query": "red car on a rainy street",
    "expected": ["car_01.jpg", "street_04.jpg"]
  }
]
```

Acceptance target from `SPEC.md`: a relevant image in the top 10 for at least 45 of 50 queries.

Record model comparison results (quality, images/s, peak VRAM) in `eval/results.md`.
