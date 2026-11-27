"""HealthTrack AI Flask application factory."""
from __future__ import annotations

import logging

from flask import Flask

import config
from app.knowledge import get_knowledge_base
from app.predictor import SymptomPredictor
from app.storage import ResultStore

logger = logging.getLogger(__name__)


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        MODEL_PATH=config.MODEL_PATH,
        DATABASE=config.DATABASE_PATH,
        MAX_CONTENT_LENGTH=config.MAX_REQUEST_BYTES,
        JSON_SORT_KEYS=False,
    )
    if test_config:
        app.config.update(test_config)

    kb = get_knowledge_base()
    app.extensions["knowledge_base"] = kb
    app.extensions["result_store"] = ResultStore(app.config["DATABASE"])

    # A missing or incompatible model must not crash the app. Prediction
    # requests then fail gracefully with "Unable to predict conditions at this time".
    try:
        app.extensions["predictor"] = SymptomPredictor.load(app.config["MODEL_PATH"], kb.symptom_ids)
    except Exception:
        logger.exception("Could not load model from %s; predictions are disabled", app.config["MODEL_PATH"])
        app.extensions["predictor"] = None

    from app.routes import bp
    app.register_blueprint(bp)

    @app.after_request
    def security_headers(response):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
        )
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    return app
