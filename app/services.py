"""Application service: the single code path from raw input to a prediction result.

Both the HTML routes and the JSON API call `predict_conditions`, so validation
and error handling behave identically in the browser and over the API.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from app.errors import PredictionError
from app.knowledge import KnowledgeBase
from app.predictor import SymptomPredictor
from app.symptoms import match_symptoms, parse_symptom_input

# Symptoms that should always prompt the user to seek prompt medical care.
RED_FLAG_SYMPTOMS = {"chest_pain", "shortness_of_breath"}


@dataclass
class PredictionResult:
    recognised: list[dict]
    unrecognised: list[str]
    predictions: list[dict]
    urgent: bool
    model_name: str

    def to_dict(self) -> dict:
        return asdict(self)


def predict_conditions(raw_input: object, predictor: SymptomPredictor | None, kb: KnowledgeBase) -> PredictionResult:
    """Validate input, map it to known symptoms and run the model.

    Raises ValidationError (bad input) or PredictionError (model unavailable,
    nothing recognised, or the model failed).
    """
    terms = parse_symptom_input(raw_input)
    if predictor is None:
        raise PredictionError("The prediction model is not available.")

    match = match_symptoms(terms, kb)
    if not match.recognised:
        raise PredictionError(
            "None of the entered symptoms were recognised. Try common terms such as "
            "'fever', 'cough' or 'headache'.",
            status_code=422,
        )

    predictions = []
    for p in predictor.predict(match.recognised):
        condition = kb.condition(p.condition)
        predictions.append({
            "condition": p.condition,
            "confidence": p.confidence,
            "description": condition.description if condition else "",
        })

    return PredictionResult(
        recognised=[{"id": s, "label": kb.symptoms[s].label} for s in match.recognised],
        unrecognised=match.unrecognised,
        predictions=predictions,
        urgent=bool(RED_FLAG_SYMPTOMS & set(match.recognised)),
        model_name=predictor.model_name,
    )
