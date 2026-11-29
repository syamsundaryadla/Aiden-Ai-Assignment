"""HealthTrack AI Flask application factory."""
from __future__ import annotations

import logging

from flask import Flask

import config
from app.knowledge import get_knowledge_base
from app.predictor import SymptomPredictor
from app.storage import ResultStore

logger = logging.getLogger(__name__)

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        MODEL_PATH=config.MODEL_PATH,
        DATABASE=config.DATABASE_PATH,
        MAX_CONTENT_LENGTH=config.MAX_REQUEST_BYTES,  # larger bodies get HTTP 413
    )
    app.config.update(test_config or {})

    kb = get_knowledge_base()
    app.extensions["knowledge_base"] = kb
    app.extensions["result_store"] = ResultStore(app.config["DATABASE"])

    # A missing or incompatible model must not crash the app: prediction
    # requests then fail gracefully with "Unable to predict conditions at this time".
    try:
        app.extensions["predictor"] = SymptomPredictor.load(app.config["MODEL_PATH"], kb.symptom_ids)
    except Exception:
        logger.exception("Could not load model from %s; predictions are disabled", app.config["MODEL_PATH"])
        app.extensions["predictor"] = None

    from app.routes import bp
    app.register_blueprint(bp)

    @app.after_request
    def add_security_headers(response):
        response.headers.update(SECURITY_HEADERS)
        return response

    return app
