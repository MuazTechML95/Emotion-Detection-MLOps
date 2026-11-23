# Emotion Detection: MLOps design

## 1. What was reviewed

Source reviewed: the public GitHub repo `MuazTechML95/-Emotion-Detection-Using-Machine-Learning`
(commit on the main branch at review time, 3 commits). Files in that repo:

- `EmotionDtaset_pynb.ipynb` — a Colab notebook, 36 cells
- `emotion.csv` — 40,000 rows, columns `tweet_id, sentiment, content`
- `RS_LabelEncoder.pkl` — saved label encoder
- `RS_Model_Vectorizer.pkl` — saved TF-IDF vectorizer
- `README.md`

No `app.py`, no `templates/` folder, no `requirements.txt`, and no trained
model file are committed, even though the notebook and README describe a Flask app.

## 2. What the original model actually does

1. Drop `tweet_id`.
2. Clean text with a regex function (called `cleanResume` in the notebook).
   It removes URLs, hashtags, mentions, punctuation and non-ASCII characters.
3. Encode `sentiment` with `LabelEncoder`.
4. TF-IDF, `sublinear_tf=True, stop_words='english', max_features=1500`.
5. Balance with `RandomOverSampler(random_state=42)` — not SMOTE, even
   though the README says SMOTE.
6. Train/test split 80/20, `random_state=42`, after oversampling.
7. Two models are trained in the notebook: RandomForest and ExtraTrees.
   ExtraTrees is saved as the final model in the notebook. No Logistic
   Regression training cell is in the notebook, even though the README lists it.

Dataset, verified from `emotion.csv` (not from the README):

- 40,000 rows, 0 empty texts, content length median 69 characters.
- 13 classes, very imbalanced:

| emotion | rows |
|---|---|
| neutral | 8,638 |
| worry | 8,459 |
| happiness | 5,209 |
| sadness | 5,165 |
| love | 3,842 |
| surprise | 2,187 |
| fun | 1,776 |
| relief | 1,526 |
| hate | 1,323 |
| empty | 827 |
| enthusiasm | 759 |
| boredom | 179 |
| anger | 110 |

After oversampling, every class is raised to the majority size, so the
training set becomes about 112,000 rows. That is why training is slower
than the raw 40,000 rows suggest.

## 3. Gaps found (these are what MLOps fixes)

1. **Not reproducible.** The notebook only runs in Colab: it uses
   `google.colab.files.upload()`, installs packages inside cells, and mixes
   exploration, training and deployment in one file.
2. **The deployed model is missing.** The Flask code in the notebook loads
   a trained model file that is not committed to the repo, so a fresh clone
   cannot run the app.
3. **No versioning.** Code is in git, but data, vectorizer, encoder and
   model have no version, and no experiment record. The README claim of
   80% accuracy cannot be checked against a saved run.
4. **README does not match the code.** SMOTE vs RandomOverSampler, and
   Logistic Regression vs the two tree models actually trained. The MLOps
   version keeps the code as the truth and corrects the docs.
5. **A secret is in the notebook.** The notebook contains a live ngrok
   authentication token in plain text. That token must be revoked/rotated
   by the repo owner. The MLOps version contains no token at all, no ngrok,
   and no secret of any kind. Deployment is by Docker, not by a temporary
   tunnel. This document deliberately does not reproduce the token.
6. **No tests, no checks, no monitoring.** There is no test for cleaning,
   no check for empty input, no API contract, and no record of what the
   live model predicts over time.
7. **Known cleaning quirk, kept on purpose for v1.** The original regex
   removes the letters `RT` and `cc` wherever they appear, not only as
   standalone words. Changing it would change the model, so v1 keeps the
   original cleaning exactly and records this as a backlog item, not a
   silent fix.

## 4. Real problems this solves for real users

- A student or reviewer clones the repo and the app actually runs.
- A new dataset version does not silently change results: data, code and
  model versions are recorded together.
- A model that looks good on accuracy but fails on a rare emotion (anger:
  only 110 examples) is visible in the per-class report, not hidden.
- A broken change cannot reach deployment: tests run first in CI.
- When live predictions drift away from the training distribution, there
  is a log and a check that shows it, instead of a guess.

## 5. MLOps workflow (this is what was built)

```
data/emotion.csv (versioned, sha256 recorded)
        |
        v
src/train.py --model-type extra_trees
  clean text -> TF-IDF (1500) -> RandomOverSampler -> train/test split
  -> metrics.json + classification report
  -> MLflow run, if mlflow is installed (params + metrics + artifacts)
  -> models/model.pkl, vectorizer.pkl, label_encoder.pkl
        |
        v
src/api.py (FastAPI)
  GET  /health          -> model loaded or not, model version, classes
  POST /predict {text}  -> {emotion, confidence, top_3}
  every prediction is logged (no raw user text) to logs/predictions.jsonl
        |
        v
tests (pytest) + GitHub Actions CI
  preprocessing tests + API tests on a small trained fixture
  smoke training run on a sample of the data
        |
        v
Dockerfile -> one container runs the API anywhere
        |
        v
src/monitor.py
  compares recent prediction distribution with training distribution
  and flags drift; retraining is then a single train.py run
```

Design choices, and why:

- **FastAPI instead of the notebook Flask + ngrok.** The Flask app was
  never committed, and ngrok is a temporary tunnel, not a deployment.
  FastAPI gives a typed `/predict` contract and an automatic docs page
  at `/docs`, which is easier to test in CI.
- **ExtraTrees as the default, RandomForest as an option.** That matches
  the notebook, where ExtraTrees is the saved final model.
- **MLflow is optional, metrics.json is not.** If mlflow is installed,
  every run is tracked. If it is not, training still works and still
  writes `metrics.json`, so the project is never blocked by a heavy
  dependency on a student's PC.
- **Models are not committed to git.** They are build artifacts, saved
  under `models/` by training and ignored by git. The delivered zip
  includes a trained model so the API runs immediately, but the repo
  itself stays clean.
- **No raw user text in prediction logs.** Only a timestamp, text length,
  predicted emotion and confidence are logged. This keeps monitoring
  useful without storing other people's messages.

## 6. What was NOT changed in v1

- The cleaning function, TF-IDF settings, oversampling method, split
  and random seed are the same as the notebook, so results are comparable.
- No new model type, no new dataset, no invented accuracy number.
  Metrics in `models/metrics.json` are the ones produced by the actual
  training run in this package.
- No secret, token or credential is included anywhere in this package.

## 7. Backlog (after v1, only with the owner's decision)

- Fix the `RT`/`cc` cleaning quirk and re-measure.
- Split before oversampling, so oversampling cannot leak test information
  into training (the notebook oversamples first, then splits; v1 keeps
  that order for comparability and flags it here).
- Try a linear model for comparison, since TF-IDF + linear models are
  often strong and much smaller than 100-tree models.
- Add a proper model registry (MLflow Model Registry) once the project
  has more than one production model version.
