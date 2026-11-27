import numpy as np
import pytest

import config
from app.errors import UNABLE_TO_PREDICT_MESSAGE, PredictionError
from app.knowledge import get_knowledge_base
from app.predictor import SymptomPredictor
from tests.conftest import BrokenModel


@pytest.fixture(scope="module")
def predictor():
    return SymptomPredictor.load(config.MODEL_PATH, get_knowledge_base().symptom_ids)


def test_returns_top_k_sorted_probabilities(predictor):
    preds = predictor.predict(["fever", "cough", "body_aches", "chills"])
    assert len(preds) == config.TOP_K >= 3
    scores = [p.confidence for p in preds]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert sum(scores) <= 1.0 + 1e-6


def test_single_weak_symptom_still_returns_at_least_three(predictor):
    assert len(predictor.predict(["fatigue"])) >= 3


@pytest.mark.parametrize("symptoms, expected", [
    (["painful_urination", "frequent_urination"], "Urinary Tract Infection"),
    (["skin_rash", "itching"], "Contact Dermatitis"),
    (["wheezing", "shortness_of_breath", "cough"], "Asthma"),
    (["excessive_thirst", "frequent_urination", "blurred_vision"], "Type 2 Diabetes"),
])
def test_classic_presentations_rank_first(predictor, symptoms, expected):
    assert predictor.predict(symptoms)[0].condition == expected


def test_no_known_symptoms_raises_unable(predictor):
    with pytest.raises(PredictionError) as exc:
        predictor.predict(["not_a_symptom"])
    assert exc.value.message == UNABLE_TO_PREDICT_MESSAGE


def test_model_exception_becomes_prediction_error(predictor):
    broken = SymptomPredictor(BrokenModel(), predictor.symptom_ids)
    with pytest.raises(PredictionError) as exc:
        broken.predict(["fever"])
    assert str(exc.value) == UNABLE_TO_PREDICT_MESSAGE


def test_non_finite_probabilities_are_rejected(predictor):
    class NaNModel:
        classes_ = ["A", "B", "C"]

        def predict_proba(self, X):
            return np.array([[np.nan, 0.5, 0.5]])

    with pytest.raises(PredictionError):
        SymptomPredictor(NaNModel(), predictor.symptom_ids).predict(["fever"])


def test_load_rejects_mismatched_vocabulary():
    with pytest.raises(ValueError, match="different symptom vocabulary"):
        SymptomPredictor.load(config.MODEL_PATH, expected_symptoms=["fever", "cough"])
