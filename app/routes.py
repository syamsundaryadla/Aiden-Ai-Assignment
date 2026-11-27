"""HTTP routes: server-rendered pages plus a small JSON API.

Pages                                   JSON API
GET  /               symptom form        GET  /api/symptoms           vocabulary for autocomplete
POST /predict        results page        POST /api/predict            predictions
POST /results        save -> redirect    POST /api/results            save, returns id
GET  /results/<id>   saved results page  GET  /api/results/<id>       saved result as JSON
"""
from __future__ import annotations

import re

from flask import Blueprint, abort, current_app, jsonify, redirect, render_template, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from app.errors import PredictionError, ValidationError
from app.services import predict_conditions

bp = Blueprint("main", __name__)

_RESULT_ID = re.compile(r"^[0-9a-f]{32}$")


def _kb():
    return current_app.extensions["knowledge_base"]


def _predictor():
    return current_app.extensions["predictor"]


def _store():
    return current_app.extensions["result_store"]


def _form_symptoms() -> list[str]:
    """Collect symptoms from the HTML form.

    The JS chip widget posts one `symptoms` field per chip; whatever is still
    typed in the text box (or everything, if JS is off) arrives as `symptoms_text`.
    """
    return request.form.getlist("symptoms") + [request.form.get("symptoms_text", "")]


def _symptom_suggestions():
    return sorted((s.label for s in _kb().symptoms.values()), key=str.lower)


# ---------------------------------------------------------------- pages

@bp.get("/")
def index():
    return render_template("index.html", suggestions=_symptom_suggestions())


@bp.post("/predict")
def predict_page():
    raw = _form_symptoms()
    try:
        result = predict_conditions(raw, _predictor(), _kb())
    except ValidationError as exc:
        return render_template("index.html", error=str(exc), suggestions=_symptom_suggestions(),
                               entered=", ".join(r for r in raw if r.strip())), 400
    except PredictionError as exc:
        return render_template("index.html", error=exc.message, error_detail=exc.detail,
                               suggestions=_symptom_suggestions(),
                               entered=", ".join(r for r in raw if r.strip())), exc.status_code
    return render_template("results.html", result=result.to_dict(), saved=None)


@bp.post("/results")
def save_page():
    # Re-run the prediction server-side from the symptoms instead of trusting
    # client-supplied predictions, so a saved record can't be tampered with.
    raw = request.form.getlist("symptoms")
    try:
        result = predict_conditions(raw, _predictor(), _kb())
    except ValidationError as exc:
        return render_template("index.html", error=str(exc), suggestions=_symptom_suggestions()), 400
    except PredictionError as exc:
        return render_template("index.html", error=exc.message, error_detail=exc.detail,
                               suggestions=_symptom_suggestions()), exc.status_code
    record = _store().save(_saved_payload(result), result.model_name)
    return redirect(url_for("main.saved_page", result_id=record["id"]), code=303)


@bp.get("/results/<result_id>")
def saved_page(result_id: str):
    record = _get_record_or_404(result_id)
    return render_template("results.html", result=record, saved=record)


# ---------------------------------------------------------------- JSON API

@bp.get("/api/symptoms")
def api_symptoms():
    kb = _kb()
    return jsonify([{"id": s.id, "label": s.label, "synonyms": list(s.synonyms)}
                    for s in sorted(kb.symptoms.values(), key=lambda s: s.label)])


@bp.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object like {\"symptoms\": [\"fever\"]}"), 400
    result = predict_conditions(payload.get("symptoms"), _predictor(), _kb())
    return jsonify(result.to_dict())


@bp.post("/api/results")
def api_save():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object like {\"symptoms\": [\"fever\"]}"), 400
    result = predict_conditions(payload.get("symptoms"), _predictor(), _kb())
    record = _store().save(_saved_payload(result), result.model_name)
    return jsonify(id=record["id"], url=url_for("main.saved_page", result_id=record["id"]),
                   **{k: v for k, v in record.items() if k != "id"}), 201


@bp.get("/api/results/<result_id>")
def api_get_saved(result_id: str):
    return jsonify(_get_record_or_404(result_id))


# ---------------------------------------------------------------- helpers & errors

def _saved_payload(result) -> dict:
    data = result.to_dict()
    data.pop("model_name")
    return data


def _get_record_or_404(result_id: str) -> dict:
    if not _RESULT_ID.match(result_id):
        abort(404)
    record = _store().get(result_id)
    if record is None:
        abort(404)
    return record


def _wants_json() -> bool:
    return request.path.startswith("/api/")


@bp.app_errorhandler(ValidationError)
def handle_validation_error(exc: ValidationError):
    return jsonify(error=str(exc)), 400


@bp.app_errorhandler(PredictionError)
def handle_prediction_error(exc: PredictionError):
    return jsonify(error=exc.message, detail=exc.detail), exc.status_code


@bp.app_errorhandler(RequestEntityTooLarge)
def handle_too_large(exc):
    if _wants_json():
        return jsonify(error="Request is too large"), 413
    return render_template("error.html", title="Request too large",
                           message="That request was too large. Please enter fewer symptoms."), 413


@bp.app_errorhandler(404)
def handle_not_found(exc):
    if _wants_json():
        return jsonify(error="Not found"), 404
    return render_template("error.html", title="Not found",
                           message="We couldn't find that page or saved result."), 404


@bp.app_errorhandler(405)
def handle_method_not_allowed(exc):
    if _wants_json():
        return jsonify(error="Method not allowed"), 405
    return redirect(url_for("main.index"))


@bp.app_errorhandler(500)
def handle_server_error(exc):
    if _wants_json():
        return jsonify(error="Something went wrong. Please try again."), 500
    return render_template("error.html", title="Something went wrong",
                           message="Something went wrong on our side. Please try again."), 500
