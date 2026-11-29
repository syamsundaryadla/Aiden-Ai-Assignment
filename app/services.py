"""The single code path from raw user input to a prediction result.

Both the HTML pages and the JSON API call `predict_conditions`, so validation
and error handling behave identically in the browser and over the API.
"""
from __future__ import annotations

from app.errors import PredictionError
from app.knowledge import KnowledgeBase
from app.predictor import SymptomPredictor
from app.symptoms import match_symptoms, parse_symptom_input

# Rule-based safety warning: never left to the probabilistic model.
RED_FLAG_SYMPTOMS = {"chest_pain", "shortness_of_breath"}


def predict_conditions(raw_input: object, predictor: SymptomPredictor | None, kb: KnowledgeBase) -> dict:
    """Validate input, map it to known symptoms and run the model.

    Raises ValidationError (bad input) or PredictionError (model unavailable,
    nothing recognised, or the model failed).
    """
    terms = parse_symptom_input(raw_input)  # validate first, even if the model is down
    if predictor is None:
        raise PredictionError("The prediction model is not available.")

    recognised, unrecognised = match_symptoms(terms, kb)
    if not recognised:
        raise PredictionError(
            "None of the entered symptoms were recognised. "
            "Try common terms such as 'fever', 'cough' or 'headache'.",
            status_code=422,
        )

    return {
        "recognised": [{"id": s, "label": kb.labels[s]} for s in recognised],
        "unrecognised": unrecognised,
        "predictions": [
            {
                "condition": p.condition,
                "confidence": p.confidence,
                "description": kb.conditions[p.condition].description,
            }
            for p in predictor.predict(recognised)
        ],
        "urgent": bool(RED_FLAG_SYMPTOMS & set(recognised)),
        "model_name": predictor.model_name,
    }
