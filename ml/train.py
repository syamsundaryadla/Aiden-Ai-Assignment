"""Train and evaluate the symptom -> condition classifier.

Pipeline
--------
1. Load the mock dataset (data/mock_symptom_dataset.csv).
2. Encode each record as a multi-hot vector over the 46-symptom vocabulary
   (1 = symptom reported, 0 = not reported).
3. Hold out a stratified 20% test set.
4. Compare candidate models with 5-fold stratified cross-validation on the
   training split, using accuracy, top-3 accuracy and log loss.
5. Select the model with the lowest CV log loss. Log loss rewards
   well-calibrated probabilities, which matters because the app shows the
   probabilities to users as "confidence".
6. Report held-out test metrics, then refit the chosen model on all data and
   save it with its feature order to models/symptom_model.joblib.

Usage:
    python -m ml.train
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, log_loss, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import BernoulliNB

import config
from app.knowledge import load_knowledge_base


def load_dataset(path=config.DATASET_PATH) -> tuple[list[list[str]], list[str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    symptoms = [row["symptoms"].split(";") if row["symptoms"] else [] for row in rows]
    labels = [row["condition"] for row in rows]
    return symptoms, labels


def encode(records: list[list[str]], symptom_ids: list[str]) -> np.ndarray:
    """Multi-hot encode symptom lists using a fixed column order."""
    index = {s: i for i, s in enumerate(symptom_ids)}
    X = np.zeros((len(records), len(symptom_ids)), dtype=np.float64)
    for row, symptoms in enumerate(records):
        for s in symptoms:
            X[row, index[s]] = 1.0
    return X


def candidate_models() -> dict:
    return {
        "bernoulli_naive_bayes": BernoulliNB(alpha=1.0),
        "logistic_regression": LogisticRegression(C=1.0, max_iter=2000, random_state=config.RANDOM_SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=config.RANDOM_SEED, n_jobs=-1
        ),
    }


def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)
    return {
        "accuracy": round(accuracy_score(y, model.predict(X)), 4),
        "top3_accuracy": round(top_k_accuracy_score(y, proba, k=3, labels=model.classes_), 4),
        "log_loss": round(log_loss(y, proba, labels=model.classes_), 4),
    }


def main() -> None:
    kb = load_knowledge_base()
    symptom_ids = kb.symptom_ids
    records, labels = load_dataset()
    X = encode(records, symptom_ids)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    scoring = {"accuracy": "accuracy", "top3_accuracy": "top_k_accuracy", "neg_log_loss": "neg_log_loss"}

    cv_results = {}
    print(f"{'model':<24}{'accuracy':>10}{'top-3':>10}{'log loss':>10}")
    for name, model in candidate_models().items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        cv_results[name] = {
            "accuracy": round(float(scores["test_accuracy"].mean()), 4),
            "top3_accuracy": round(float(scores["test_top3_accuracy"].mean()), 4),
            "log_loss": round(float(-scores["test_neg_log_loss"].mean()), 4),
        }
        r = cv_results[name]
        print(f"{name:<24}{r['accuracy']:>10.4f}{r['top3_accuracy']:>10.4f}{r['log_loss']:>10.4f}")

    best_name = min(cv_results, key=lambda n: cv_results[n]["log_loss"])
    print(f"\nSelected model: {best_name} (lowest cross-validated log loss)")

    best = candidate_models()[best_name].fit(X_train, y_train)
    test_metrics = evaluate(best, X_test, y_test)
    report = classification_report(y_test, best.predict(X_test), output_dict=True, zero_division=0)
    per_class_f1 = {c: round(report[c]["f1-score"], 4) for c in sorted(set(y))}
    print(f"Held-out test metrics: {test_metrics}")

    # Refit on all data for the deployed model; reported metrics stay the held-out ones.
    final_model = candidate_models()[best_name].fit(X, y)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "symptom_ids": symptom_ids,
            "sklearn_version": sklearn.__version__,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        config.MODEL_PATH,
    )

    metrics = {
        "dataset": {
            "records": len(y),
            "conditions": len(set(y)),
            "symptoms": len(symptom_ids),
            "train_size": len(y_train),
            "test_size": len(y_test),
        },
        "cross_validation_5fold": cv_results,
        "selected_model": best_name,
        "selection_criterion": "lowest cross-validated log loss",
        "held_out_test": test_metrics,
        "held_out_per_class_f1": per_class_f1,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved model to {config.MODEL_PATH} and metrics to {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
