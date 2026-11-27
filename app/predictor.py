"""Thin wrapper around the trained scikit-learn model.

Responsibilities:
  * load the saved artifact and check it matches the current symptom vocabulary;
  * turn canonical symptom ids into the model's feature vector;
  * return the top-k conditions with probabilities, and convert every failure
    into a PredictionError so the web layer can respond gracefully.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

import config
from app.errors import PredictionError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    condition: str
    confidence: float  # model probability in [0, 1]


class SymptomPredictor:
    def __init__(self, model, symptom_ids: list[str], model_name: str = "unknown"):
        self.model = model
        self.symptom_ids = list(symptom_ids)
        self.model_name = model_name
        self._index = {s: i for i, s in enumerate(self.symptom_ids)}

    @classmethod
    def load(cls, path: Path = config.MODEL_PATH, expected_symptoms: list[str] | None = None) -> "SymptomPredictor":
        artifact = joblib.load(path)
        for key in ("model", "symptom_ids"):
            if key not in artifact:
                raise ValueError(f"Model artifact at {path} is missing {key!r}")
        if expected_symptoms is not None and list(artifact["symptom_ids"]) != list(expected_symptoms):
            raise ValueError(
                "Model was trained on a different symptom vocabulary; re-run `python -m ml.train`"
            )
        return cls(artifact["model"], artifact["symptom_ids"], artifact.get("model_name", "unknown"))

    def vectorise(self, symptom_ids: list[str]) -> np.ndarray:
        x = np.zeros((1, len(self.symptom_ids)))
        for sid in symptom_ids:
            x[0, self._index[sid]] = 1.0
        return x

    def predict(self, symptom_ids: list[str], top_k: int = config.TOP_K) -> list[Prediction]:
        known = [s for s in symptom_ids if s in self._index]
        if not known:
            raise PredictionError("None of the entered symptoms were recognised.", status_code=422)
        try:
            proba = np.asarray(self.model.predict_proba(self.vectorise(known))[0], dtype=float)
        except Exception as exc:  # any model failure becomes a graceful error
            logger.exception("Model prediction failed")
            raise PredictionError() from exc
        if proba.ndim != 1 or proba.size == 0 or not np.all(np.isfinite(proba)):
            logger.error("Model returned invalid probabilities: %r", proba)
            raise PredictionError()

        # Always return the top-k by probability (no threshold), sorted descending.
        order = np.argsort(proba)[::-1][:top_k]
        return [Prediction(str(self.model.classes_[i]), round(float(proba[i]), 4)) for i in order]
