# Verification (run here, 2026-10-27)

All numbers below are from actual runs of this package, not from the
original README.

## Tests

- `python -m pytest tests/ -q` — **6 passed** in 3.34 seconds.
  (1 warning only: a Starlette deprecation notice about httpx in the
  test client. It does not affect results.)

## Full training

- Command: `python -m src.train --no-mlflow`
- Time: **4 minutes 26 seconds**
- Rows: 40,000 used, 112,294 after RandomOverSampler
- Model: ExtraTrees (default, as in the original notebook)
- **Test accuracy: 0.7941** (22,459 test rows)
- The original README claims 80%. This run gives 79.41%, which is
  consistent with that claim, not identical to it. The difference is
  expected: library versions and the exact split handling differ from
  the original Colab run, and no accuracy number was copied from the README.

Per-class highlights from `models/classification_report.txt`:

- Strong: anger F1 0.96, boredom 0.97, enthusiasm 0.92, fun 0.92,
  hate 0.93, relief 0.91.
- Weak: **neutral F1 0.37** (precision 0.41, recall 0.34) and
  **worry F1 0.41** (precision 0.46, recall 0.37). These two emotions
  are confused with each other and with other classes. This is the
  main model weakness to work on next, not a hidden failure.

## API check (full trained model)

- `GET /health` — status ok, 13 classes listed.
- `POST /predict {"text": "I am so happy today"}` — happiness, 0.45
- `POST /predict {"text": "I feel sad and lonely"}` — sadness, 0.43
- `POST /predict {"text": "This is amazing, I love it"}` — love, 0.72
- `POST /predict {"text": "   "}` — 422, as intended.
- `python -m src.monitor` — ran and printed the live vs training
  distribution after those predictions (gaps are large with only
  3 predictions, which is expected and is why monitoring needs volume).

## Model size — important

- `models/model.pkl` from full training is **906 MB**.
- That is why the delivered zip does **not** include `model.pkl`.
  A 906 MB file does not belong in a chat attachment or in git, and it
  makes the Docker image impractical as well.
- The zip does include `vectorizer.pkl`, `label_encoder.pkl`,
  `metrics.json` and `classification_report.txt`.
- To run the API, train once on your PC (one command, about 5 minutes
  on a normal PC, 4m26s here), which recreates `model.pkl` locally.
- If you want a smaller deployable model, that is a follow-up decision:
  fewer trees, a depth limit, or a linear model would shrink it a lot,
  but each option changes accuracy and must be re-measured. It was not
  done silently in v1.
