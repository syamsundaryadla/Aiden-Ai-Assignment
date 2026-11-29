# HealthTrack AI: Symptom Checker

A web app where a patient types their symptoms and gets a list of possible health
conditions with confidence scores, predicted by a machine-learning model trained
on a mock dataset. Results can be saved and opened later with a link.

> ⚠️ **Not medical advice.** This is a demo built on made-up data.

| Symptom form | Results |
| --- | --- |
| ![Symptom form](docs/screenshots/symptom-form.png) | ![Results](docs/screenshots/saved-results.png) |

---

## How to run

Needs **Python 3.10–3.12**.

```bash
git clone https://github.com/syamsundaryadla/Aiden-Ai-Assignment.git
cd Aiden-Ai-Assignment
pip install -r requirements.txt

python -m ml.train     # train the model (about 10 seconds)
python run.py          # start the app
```

Open **http://127.0.0.1:5000**.

Run the tests:

```bash
python -m pytest
```

---

## How to use it

1. Type your symptoms separated by commas, e.g. `fever, cough, headache`.
   Everyday words and small typos work (`tummy ache`, `feverr`).
2. Click **Check symptoms**.
3. You see the top 5 possible conditions with confidence scores.
4. Click **Save results** to get a link you can open later.

---

## Requirements checklist

| Requirement | How it works |
|---|---|
| Symptom form with validation | Submitting with no symptoms shows **"Please enter at least one symptom"**. |
| ML model on a mock dataset | A Naive Bayes model predicts conditions with a confidence score. |
| Results page and saving | Shows the top 5 conditions with scores. **Save results** stores them and gives a link. |
| Error handling | If no prediction can be made, it shows **"Unable to predict conditions at this time"**. |
| README | This file. |

---

## The model

**Data.** There was no real dataset, so I created one:
- `data/conditions.json` lists 20 conditions and 46 symptoms, with how likely
  each symptom is for each condition (e.g. flu → fever 90%).
- `ml/generate_dataset.py` uses it to create 5,000 fake patient records. Some
  symptoms are randomly left out and some random ones are added, to make it
  realistic.

**Training.** `ml/train.py` turns each record into 46 yes/no values (one per
symptom). It then compares three models using 5-fold cross-validation:

| Model | Accuracy | Accuracy@3 |
|---|---|---|
| Logistic regression | 93.2% | 98.6% |
| Random forest | 92.4% | 98.2% |
| **Naive Bayes (chosen)** | **93.8%** | **98.9%** |

*Accuracy@3* = the correct condition is somewhere in the top 3.

I chose **Naive Bayes** because it scored best and gave the most reliable
confidence scores (lowest log loss). On a separate test set it reached
**93.7% accuracy and 99.2% accuracy@3**. All results are saved in
`models/metrics.json`.

---

## Example inputs and outputs

| Input | Output |
|---|---|
| *(empty)* | "Please enter at least one symptom" |
| `headache` | Tension Headache 86%, Migraine 7%, Ear Infection 4% |
| `painful urination, frequent urination` | Urinary Tract Infection 99.8% |
| `sneezing, itchy eyes, watery eyes` | Seasonal Allergies 99.9% |
| `fever, cough, chest pain` | Pneumonia 98.6%, plus a "see a doctor" warning |
| `asdfgh` | "Unable to predict conditions at this time" |

---

## Project structure

```
app/
  routes.py      web pages and API
  services.py    main logic: check input → match symptoms → predict
  symptoms.py    input validation and symptom matching
  predictor.py   loads the model and returns the top 5 conditions
  storage.py     saves results in a SQLite database
  errors.py      error types and messages
  templates/     HTML pages
ml/
  generate_dataset.py   creates the mock dataset
  train.py              compares models and saves the best one
data/            knowledge base and mock dataset
tests/           automated tests
```

How a request flows:

```
form → routes.py → services.py → check input → match symptoms → model → results page
```

---

## Key decisions

- **Flask with simple HTML pages:** easy to build, test and run.
- **One main function (`predict_conditions`)** handles every request, so the
  page and the API behave the same way.
- **Always show the top 5 conditions**, so there are always at least 3 results.
- **Strict typo matching:** small typos are fixed, but nonsense words are not
  guessed.
- **Save recomputes the prediction on the server**, so saved results can't be faked.
- **The trained model is not committed to git.** It's built by `python -m ml.train`.

---

## Error handling

| Situation | What the user sees |
|---|---|
| No symptoms entered | "Please enter at least one symptom" |
| Symptoms not recognised | "Unable to predict conditions at this time" |
| Model file missing | "Unable to predict conditions at this time" (the app doesn't crash) |
| Model fails while predicting | "Unable to predict conditions at this time" |

---

## Tests

54 automated tests (`python -m pytest`) check:
- both error messages;
- that at least 3 predictions are returned;
- saving and reloading results;
- the missing-model and crashing-model cases;
- input limits and safe HTML output.

---

## Limitations

- The data is made up, and the app covers only 20 conditions.
- Naive Bayes is often over-confident (scores above 95%).
- It doesn't consider age, severity or how long symptoms have lasted.

---

## AI usage

**Tool used:** Claude Code (AI coding assistant) in VS Code.

**How I worked:** I planned the architecture and design decisions, then used
Claude Code to generate the code (the app, dataset generator, training script,
tests and README draft). After that I checked the outputs myself.

**What I verified:**
1. **Model metrics:** ran the training and checked accuracy and accuracy@3.
2. **Model comparison:** compared logistic regression, random forest and Naive
   Bayes, and chose Naive Bayes as the main model because it scored best.
3. **Different inputs:** tested empty input and 1, 2 and 3 symptoms (see the
   examples table), and checked that the predictions made sense.
4. **Error handling:** checked the message when no prediction can be made, and
   that the app handles a missing or failing model without crashing.
5. **Tests:** ran `python -m pytest`, and all 54 tests pass.
