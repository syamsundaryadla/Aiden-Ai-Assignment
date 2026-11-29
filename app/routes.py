"""HTTP routes: server-rendered pages plus a small JSON API.

Pages                                    JSON API
GET  /               symptom form        POST /api/predict        predictions
POST /predict        results page        POST /api/results        save, returns id
POST /results        save -> redirect    GET  /api/results/<id>   saved result
GET  /results/<id>   saved results page
"""
from __future__ import annotations

import re

from flask import Blueprint, abort, current_app, jsonify, redirect, render_template, request, url_for

from app.errors import PredictionError, ValidationError
from app.services import predict_conditions

bp = Blueprint("main", __name__)

RESULT_ID = re.compile(r"^[0-9a-f]{32}$")


def _predict(raw):
    ext = current_app.extensions
    return predict_conditions(raw, ext["predictor"], ext["knowledge_base"])


def _save(result: dict) -> dict:
    payload = {k: v for k, v in result.items() if k != "model_name"}
    return current_app.extensions["result_store"].save(payload, result["model_name"])


def _load_saved(result_id: str) -> dict:
    record = RESULT_ID.match(result_id) and current_app.extensions["result_store"].get(result_id)
    if not record:
        abort(404)
    return record


def _json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValidationError('Request body must be JSON like {"symptoms": ["fever"]}')
    return body


# ---------------------------------------------------------------- pages

@bp.get("/")
def index():
    return render_template("index.html")


@bp.post("/predict")
def predict_page():
    return render_template("results.html", result=_predict(request.form.get("symptoms")), saved=None)


@bp.post("/results")
def save_page():
    # The form sends only symptoms; predictions are recomputed on the server so
    # a saved record can't be forged.
    record = _save(_predict(request.form.get("symptoms")))
    return redirect(url_for("main.saved_page", result_id=record["id"]), code=303)  # POST/Redirect/GET


@bp.get("/results/<result_id>")
def saved_page(result_id: str):
    record = _load_saved(result_id)
    return render_template("results.html", result=record, saved=record)


# ---------------------------------------------------------------- JSON API

@bp.post("/api/predict")
def api_predict():
    return jsonify(_predict(_json_body().get("symptoms")))


@bp.post("/api/results")
def api_save():
    record = _save(_predict(_json_body().get("symptoms")))
    return jsonify({**record, "url": url_for("main.saved_page", result_id=record["id"])}), 201


@bp.get("/api/results/<result_id>")
def api_get_saved(result_id: str):
    return jsonify(_load_saved(result_id))


# ---------------------------------------------------------------- errors
# API requests get JSON; page requests re-render the form with the message.

def _is_api() -> bool:
    return request.path.startswith("/api/")


@bp.app_errorhandler(ValidationError)
def handle_validation_error(exc: ValidationError):
    if _is_api():
        return jsonify(error=str(exc)), 400
    return render_template("index.html", error=str(exc), entered=request.form.get("symptoms", "")), 400


@bp.app_errorhandler(PredictionError)
def handle_prediction_error(exc: PredictionError):
    if _is_api():
        return jsonify(error=exc.message, detail=exc.detail), exc.status_code
    return render_template("index.html", error=exc.message, error_detail=exc.detail,
                           entered=request.form.get("symptoms", "")), exc.status_code


@bp.app_errorhandler(404)
def handle_not_found(exc):
    if _is_api():
        return jsonify(error="Not found"), 404
    return render_template("index.html", error="We couldn't find that page or saved result."), 404
