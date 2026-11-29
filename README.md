# HealthTrack AI: Symptom Checker

A small web app where a patient enters their symptoms in their own words and gets
a ranked list of possible health conditions, each with a confidence score. The
predictions come from a machine-learning model trained on a **mock** dataset. You
can save results and open them later through a shareable link.

> ⚠️ **Not medical advice.** This is a demo for a fictional company. The model is
> trained on synthetic data, and its confidence scores are model probabilities,
> not clinical likelihoods.

| Symptom form | Saved results |
| --- | --- |
| ![Symptom form](docs/screenshots/symptom-form.png) | ![Saved results](docs/screenshots/saved-results.png) |

---

## Contents

- [Quick start](#quick-start)
- [How the requirements are met](#how-the-requirements-are-met)
- [Using the app](#using-the-app)
- [The model: data, training and evaluation](#the-model-data-training-and-evaluation)
- [Architecture](#architecture)
- [API reference and examples](#api-reference-and-examples)
- [Key decisions](#key-decisions)
- [Security and correctness](#security-and-correctness)
- [Testing](#testing)
- [Limitations and next steps](#limitations-and-next-steps)
- [AI usage](#ai-usage)

---

## Quick start

Requires **Python 3.10, 3.11 or 3.12** (developed on 3.11). The pinned `numpy==1.26.4` has no wheels for Python 3.13+, and the pins are kept exact because the saved model is a scikit-learn pickle.

```bash
git clone <this-repo-url> healthtrack-ai
cd healthtrack-ai

python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

pip install -r requirements.txt
python -m ml.train      # trains the model (~10 s), writes models/symptom_model.joblib
python run.py
```

Then open **http://127.0.0.1:5000**.

The trained model is a build artifact, so it is git-ignored and produced by
`python -m ml.train`. If you skip that step, the app still starts but answers
"Unable to predict conditions at this time". The mock dataset is committed so
reviewers can inspect it. It is deterministic and can be regenerated with:

```bash
python -m ml.generate_dataset   # writes data/mock_symptom_dataset.csv (seed 42)
```

Run the tests:

```bash
python -m pytest   # trains the model first if it is missing
```

Saved results go to a SQLite file at `instance/healthtrack.sqlite3`, which is
created automatically and git-ignored.

---

## How the requirements are met

| # | Requirement | Where it lives | How to see it |
|---|---|---|---|
| Must | Symptom form, validation of at least one symptom | `templates/index.html`, `static/js/symptom-form.js`, `app/symptoms.py` | Click **Check symptoms** with the box empty. Shows **"Please enter at least one symptom"**. Checked in the browser *and* on the server (HTTP 400). |
| Must | ML model on a mock dataset returns conditions with confidence | `data/conditions.json`, `ml/generate_dataset.py`, `ml/train.py`, `app/predictor.py` | Enter `fever, cough, loss of smell`. Shows conditions with % confidence. |
| Should | Results page with at least 3 conditions and scores, plus a save option | `templates/results.html`, `app/routes.py`, `app/storage.py` | Always shows the **top 5**. **Save results** stores them and redirects to a shareable `/results/<id>` page with a **Download JSON** button. |
| Should | Graceful handling when no prediction can be made | `app/errors.py`, `app/predictor.py`, `app/services.py` | Enter `asdfgh`. Shows **"Unable to predict conditions at this time"**. The same message appears if the model file is missing or the model crashes. |
| Could | README with run steps, model overview, input/output examples | this file | — |

---

## Using the app

1. Type your symptoms separated by commas, or click the **Common** quick-add
   buttons. Typos and everyday wording work: `feverr`, `tummy ache`, `throwing up`,
   `can't sleep`.
2. Click **Check symptoms**.
3. The results page shows:
   - the symptoms the app recognised, and any it ignored;
   - the 5 most likely conditions, each with a confidence bar and a short description;
   - a note when the model isn't confident (top score below 40%);
   - a prominent warning if you reported a red-flag symptom (chest pain,
     shortness of breath).
4. Click **Save results** to get a permanent page you can bookmark or share with a
   doctor, or download the result as JSON.

The form also works with JavaScript turned off: the server performs the same
validation.

---

## The model: data, training and evaluation

### 1. Mock dataset

There was no real dataset, so I built a small **knowledge base**
(`data/conditions.json`) and generated patient records from it.

- **46 symptoms**, each with a display label and synonyms (e.g. `abdominal_pain`
  ← "stomach ache", "tummy ache", "cramps").
- **20 conditions**, each with a symptom profile `P(symptom | condition)`. For
  example, Influenza has fever 0.90, body aches 0.85 and cough 0.70.

`ml/generate_dataset.py` samples **250 records per condition** (5,000 in total,
seed 42). To keep the task from being trivially easy, it adds realistic noise:

- each profile symptom appears only with its probability, so even core symptoms
  are often missing;
- every *unrelated* symptom has a 2% chance of appearing (comorbidities, reporting
  noise);
- several conditions deliberately overlap: **cold / flu / COVID-19 / sinusitis**,
  **migraine / tension headache**, **gastroenteritis / food poisoning**.

### 2. Features

Each record becomes a **multi-hot vector** of 46 binary features (1 = symptom
reported). The column order is saved with the model, and the app checks it at
start-up, so a model trained on a different vocabulary can't be loaded by
mistake.

### 3. Model comparison

`ml/train.py` holds out a stratified 20% test set, then compares three models
with **5-fold stratified cross-validation** on the remaining 80%:

| Model | CV accuracy | CV top-3 accuracy | CV log loss |
|---|---|---|---|
| **Bernoulli Naive Bayes** ✅ | **0.938** | **0.989** | **0.178** |
| Logistic regression | 0.932 | 0.986 | 0.225 |
| Random forest (300 trees) | 0.924 | 0.982 | 0.447 |

**Selection criterion: lowest log loss.** The app shows probabilities to users as
"confidence", so I chose the metric that rewards *well-calibrated*
probabilities, not just a correct top-1 answer. Top-3 accuracy is also tracked,
because the UI shows a ranked list.

**Held-out test set (1,000 records):** accuracy **0.937**, top-3 accuracy
**0.992**, log loss **0.200**. Per-class F1 is lowest for the overlapping groups
(Food Poisoning 0.85, Gastroenteritis 0.86, Influenza 0.89, Tension Headache
0.90), which is the expected and intended difficulty. All numbers are in
`models/metrics.json`.

After evaluation, the chosen model is **refit on all 5,000 records** for
deployment. The reported metrics are still the held-out ones.

### 4. Why Naive Bayes wins (an honest note)

The generator creates each symptom independently given the condition. That is
exactly the assumption Bernoulli Naive Bayes makes, so it is close to the "true"
model for this data. On real patient data, where symptoms are correlated,
logistic regression or gradient boosting would probably do better. The training
script compares candidates automatically, so swapping datasets needs no code
changes.

Two behaviours to be aware of:

- **Overconfidence.** Naive Bayes multiplies evidence from many features, so its
  top probability is often above 95%. Log loss is still the best of the three,
  but in production I'd add probability calibration (`CalibratedClassifierCV`).
- **Absent symptoms count as evidence.** Bernoulli NB treats "not reported" as
  "not present". For example, `headache` alone ranks *tension headache* above
  *migraine*, because migraine usually comes with light sensitivity.

### 5. Inference

`app/predictor.py` maps the recognised symptoms to the feature vector, calls
`predict_proba` and returns the **top 5 conditions sorted by probability**. There
is no probability threshold, so at least 3 conditions are always shown. Any
exception or non-finite output becomes a `PredictionError`, which the user sees
as "Unable to predict conditions at this time".

---

## Architecture

```
healthtrack-ai/
├── run.py                  # dev server entry point
├── config.py               # paths, limits (max 20 symptoms × 60 chars), TOP_K = 5
├── data/
│   ├── conditions.json     # mock knowledge base: symptoms, synonyms, condition profiles
│   └── mock_symptom_dataset.csv
├── ml/
│   ├── generate_dataset.py # knowledge base -> noisy synthetic records
│   └── train.py            # CV model comparison, evaluation, save artifact + metrics
├── models/
│   ├── symptom_model.joblib  # git-ignored, created by ml/train.py
│   └── metrics.json
├── app/
│   ├── __init__.py         # Flask app factory, model loading, security headers
│   ├── routes.py           # HTML pages + JSON API (thin: no business logic)
│   ├── services.py         # predict_conditions(): the ONE input -> result path
│   ├── symptoms.py         # input validation + free text -> symptom ids
│   ├── predictor.py        # model wrapper, top-k, failure handling
│   ├── storage.py          # SQLite persistence for saved results
│   ├── knowledge.py        # loads + validates conditions.json
│   ├── errors.py           # ValidationError / PredictionError + exact messages
│   ├── templates/          # Jinja2 (auto-escaped)
│   └── static/             # CSS + a small JS file (instant validation, quick-add)
└── tests/                  # 54 pytest tests
```

**Request flow**

```
form / JSON ─▶ routes.py ─▶ services.predict_conditions()
                               ├─ symptoms.parse_symptom_input()  → ValidationError (400)
                               ├─ symptoms.match_symptoms()        → none recognised → PredictionError (422)
                               └─ predictor.predict()              → model missing/crash → PredictionError (503)
                           ◀─ result dict ─▶ results.html or JSON
```

---

## API reference and examples

The pages and the JSON API share the same service function, so they validate and
fail in exactly the same way.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/predict` | `{"symptoms": [...]}` → predictions |
| `POST` | `/api/results` | `{"symptoms": [...]}` → saves and returns `{id, url, ...}` (201) |
| `GET` | `/api/results/<id>` | A saved result |

**Successful prediction** (real output):

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"symptoms": ["fever", "cough", "loss of smell", "tiredness"]}'
```

```json
{
  "model_name": "bernoulli_naive_bayes",
  "predictions": [
    {"condition": "COVID-19",        "confidence": 0.9666, "description": "A respiratory illness caused by the SARS-CoV-2 virus."},
    {"condition": "Pneumonia",       "confidence": 0.0319, "description": "An infection that inflames the air sacs in one or both lungs."},
    {"condition": "Influenza (Flu)", "confidence": 0.0012, "description": "A contagious respiratory illness caused by influenza viruses, usually with sudden onset."},
    {"condition": "Sinusitis",       "confidence": 0.0002, "description": "Inflammation of the sinuses, often following a cold."},
    {"condition": "Common Cold",     "confidence": 0.0001, "description": "A mild viral infection of the nose and throat."}
  ],
  "recognised": [
    {"id": "fever", "label": "Fever"},
    {"id": "cough", "label": "Cough"},
    {"id": "loss_of_taste_smell", "label": "Loss of taste or smell"},
    {"id": "fatigue", "label": "Fatigue"}
  ],
  "unrecognised": [],
  "urgent": false
}
```

Note that "loss of smell" and "tiredness" were mapped through synonyms.

**Empty input**: `{"symptoms": []}` → `400`

```json
{"error": "Please enter at least one symptom"}
```

**Nothing recognisable**: `{"symptoms": ["asdfgh"]}` → `422`

```json
{"error": "Unable to predict conditions at this time",
 "detail": "None of the entered symptoms were recognised. Try common terms such as 'fever', 'cough' or 'headache'."}
```

**Model unavailable or crashing** → `503` with
`{"error": "Unable to predict conditions at this time", ...}`. No internal error
details are leaked.

| Example input | Top prediction |
|---|---|
| `painful urination, frequent urination` | Urinary Tract Infection |
| `headache, light sensitivity, nausea` | Migraine (99%) |
| `sneezing, itchy eyes, watery eyes` | Seasonal Allergies |
| `fever, cough, chest pain` | Pneumonia, plus a red-flag warning |
| `feverr, tummy ache, throwing up` | Food Poisoning, then Gastroenteritis |

---

## Key decisions

- **Flask + server-rendered pages, with JS as an enhancement.** The core flow
  (form → results → save) is plain HTML forms, so it works without JavaScript and
  is easy to test with Flask's test client. A small JS file only adds instant
  validation and quick-add buttons. I chose not to use a SPA framework: it would have doubled
  the surface area for a 6-hour build.
- **One service function for pages and API.** `services.predict_conditions()`
  holds all validation and error logic, and `routes.py` only translates results
  into HTML or JSON. This is why the exact error messages are guaranteed to match
  in both places.
- **Knowledge base → generator → model.** I didn't hand-write a CSV. I encoded
  *what each condition looks like* once, then generated data from it. The mock
  data is reproducible, tunable and documented, and the same file provides the
  symptom vocabulary and synonyms the app uses for matching.
- **Strict fuzzy matching (cutoff 0.8).** Small typos are fixed, but gibberish is
  reported as unrecognised and never silently guessed. In a health context a
  wrong guess is worse than asking the user to rephrase.
- **Always top 5, never thresholded.** A threshold could leave fewer than three
  results. Low confidence is instead shown as an explicit note.
- **Model chosen by log loss.** Users see probabilities, so calibration matters
  more than raw accuracy.
- **Save re-runs the prediction on the server.** The save form only sends the
  symptom ids, and the server recomputes the predictions. A user can't store
  forged results under the app's name.
- **SQLite + random UUID links.** No accounts or personal data are needed. A
  128-bit random id makes saved links unguessable.
- **Model is built, not committed.** The `.joblib` file is a build artifact, so
  it's git-ignored and reproduced by `python -m ml.train` (deterministic, seed 42).
  Scikit-learn is pinned (`1.5.2`), because joblib pickles aren't
  portable across versions, and the artifact records the version it was built
  with.

## Security and correctness

- Input limits: at most 20 symptoms of 60 characters each; request bodies are
  capped at 16 KB (`413` beyond that); type checks on JSON input.
- Output escaping: Jinja auto-escaping on the server; JS only sets `textContent`.
  A test checks that `<script>` input is escaped.
- Headers: a strict `Content-Security-Policy` (no inline scripts or styles at
  all), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`.
- SQL: parameterised queries only. Result ids are checked against `^[0-9a-f]{32}$`
  before any lookup.
- Failures: model load errors are logged, and the app still starts (predictions
  return the "unable" message). Model exceptions never reach the user.
- Privacy: only symptoms and predictions are stored. No names or contact details.
- Not included (out of scope for a demo): authentication, rate limiting, CSRF
  tokens. The app has no user accounts or state to protect, so CSRF has no impact
  here, but I'd add all three before a real deployment.

## Testing

```bash
python -m pytest        # 54 tests, ~5 s
```

| File | Covers |
|---|---|
| `test_symptoms.py` | empty/whitespace input → exact message; splitting, normalising, deduplicating; length/count/type limits; synonym and typo matching; gibberish is *not* matched |
| `test_predictor.py` | top-5 sorted probabilities in [0, 1]; ≥3 results even for a single weak symptom; classic presentations rank first; crashing or NaN model → `PredictionError`; vocabulary mismatch is rejected |
| `test_api.py` | every acceptance-criteria message and status code over JSON; missing and crashing model; save/fetch round trip; forged predictions ignored; 404 / 413; security headers |
| `test_pages.py` | the same flows through the HTML pages: empty form error, ≥3 scores on the results page, unable message, save → redirect → saved page, XSS escaping |
| `test_ml_pipeline.py` | generator is deterministic and valid; multi-hot encoding; committed dataset, trained model and metrics are consistent with the knowledge base |

The "unable to predict" path is tested in three separate ways: unrecognised
input, a missing model file (`MODEL_PATH` pointed at a non-existent file), and a
model that raises at prediction time (`BrokenModel` stub).

## Limitations and next steps

- The data is synthetic, and 20 conditions is a tiny slice of medicine. The
  pipeline is built so that a real labelled dataset can replace the generator.
- Naive Bayes probabilities are overconfident. Next step: calibration, plus a
  reliability diagram in the evaluation.
- The app ignores severity, duration, age and sex, which matter a lot clinically.
- Symptom matching is lexical. Sentence embeddings would handle descriptions like
  "my head is pounding".
- Before production: authentication for saved results, rate limiting, a
  production WSGI server (e.g. gunicorn/waitress), and a retention policy for
  saved data.

---

## AI usage

**Tool used:** Claude Code (Anthropic's AI coding assistant), in VS Code.

### How I worked

I planned the architecture and design decisions, then used Claude Code to
generate the code. I then verified the outputs myself, checking the model's
metrics, its predictions and every error path.

**Architecture and decisions:**
- a layered Flask app: routes → one service function → symptom matching → model wrapper;
- a mock knowledge base that both generates the dataset and drives symptom matching;
- comparing several models and choosing one by its metrics;
- the top 5 conditions always shown;
- clear error handling for bad input and for model failures.

**Generated with Claude Code:**
- the Flask app, templates, CSS and JavaScript;
- the knowledge base and the dataset generator;
- the training and evaluation script;
- the pytest suite;
- the first draft of this README;
- a later clean-up pass that removed unused code and files.

### What I verified

**1. Model accuracy and accuracy@3.** I ran `python -m ml.train` and checked the
metrics in `models/metrics.json`.
- Accuracy: whether the top prediction is correct.
- Accuracy@3: whether the true condition appears in the top 3.

**2. Comparison of the three models.** I compared logistic regression, random
forest and Naive Bayes using 5-fold cross-validation:

| Model | Accuracy | Accuracy@3 | Log loss |
|---|---|---|---|
| Logistic regression | 0.932 | 0.986 | 0.225 |
| Random forest | 0.924 | 0.982 | 0.447 |
| **Naive Bayes (selected)** | **0.938** | **0.989** | **0.178** |

I selected **Naive Bayes** as the main model. It had the best accuracy and
accuracy@3, and the lowest log loss, which means its confidence scores are the
most reliable. On the held-out test set it scored **0.937 accuracy and 0.992
accuracy@3**.

**3. Outputs for different inputs.** I tested the app with no symptoms and with
1, 2 and 3 symptoms, and checked that the predictions made sense:

| Input | Result |
|---|---|
| *(empty)* | "Please enter at least one symptom" (HTTP 400) |
| 1 symptom: `headache` | Tension Headache 86%, Migraine 7%, Ear Infection 4% |
| 2 symptoms: `painful urination, frequent urination` | Urinary Tract Infection 99.8% |
| 3 symptoms: `sneezing, itchy eyes, watery eyes` | Seasonal Allergies 99.9% |
| 3 symptoms: `fever, cough, chest pain` | Pneumonia 98.6%, plus the urgent-care warning |

Every valid input returned at least 3 conditions with confidence scores, sorted
from highest to lowest.

**4. Error handling.**
- **No prediction possible:** symptoms the app doesn't recognise (e.g. `asdfgh`)
  show "Unable to predict conditions at this time" instead of an empty page.
- **Model fails to load:** I removed the model file and restarted the app. It
  still started, and predictions showed "Unable to predict conditions at this
  time" (HTTP 503) instead of crashing.
- **Model errors during prediction:** a test replaces the model with one that
  raises an error. The user sees the same message, and no internal error details
  are exposed.

**5. Automated tests.** I ran `python -m pytest`, and all 54 tests pass. They
cover the cases above, saving and reloading results, input limits and HTML
escaping.
