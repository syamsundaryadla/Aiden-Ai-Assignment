"""JSON API tests, including the exact acceptance-criteria messages."""
import config
from app.errors import EMPTY_INPUT_MESSAGE, UNABLE_TO_PREDICT_MESSAGE


def test_predict_returns_conditions_with_confidence(client):
    res = client.post("/api/predict", json={"symptoms": ["fever", "cough", "loss of smell"]})
    assert res.status_code == 200
    body = res.get_json()
    preds = body["predictions"]
    assert len(preds) >= 3
    assert all({"condition", "confidence", "description"} <= p.keys() for p in preds)
    scores = [p["confidence"] for p in preds]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= s <= 1 for s in scores)
    assert preds[0]["condition"] == "COVID-19"
    assert [s["id"] for s in body["recognised"]] == ["fever", "cough", "loss_of_taste_smell"]


def test_predict_accepts_comma_separated_string(client):
    res = client.post("/api/predict", json={"symptoms": "sneezing, itchy eyes, watery eyes"})
    assert res.status_code == 200
    assert res.get_json()["predictions"][0]["condition"] == "Seasonal Allergies"


def test_empty_symptoms_returns_exact_message(client):
    for payload in ({"symptoms": []}, {"symptoms": ""}, {"symptoms": ["  "]}, {}):
        res = client.post("/api/predict", json=payload)
        assert res.status_code == 400
        assert res.get_json()["error"] == EMPTY_INPUT_MESSAGE


def test_non_json_body_is_rejected(client):
    res = client.post("/api/predict", data="fever", content_type="text/plain")
    assert res.status_code == 400


def test_unrecognised_symptoms_return_unable_message(client):
    res = client.post("/api/predict", json={"symptoms": ["asdfgh", "qwerty"]})
    assert res.status_code == 422
    body = res.get_json()
    assert body["error"] == UNABLE_TO_PREDICT_MESSAGE
    assert "recognised" in body["detail"]


def test_missing_model_returns_unable_message(app_without_model):
    res = app_without_model.test_client().post("/api/predict", json={"symptoms": ["fever"]})
    assert res.status_code == 503
    assert res.get_json()["error"] == UNABLE_TO_PREDICT_MESSAGE


def test_crashing_model_returns_unable_message(broken_client):
    res = broken_client.post("/api/predict", json={"symptoms": ["fever"]})
    assert res.status_code == 503
    body = res.get_json()
    assert body["error"] == UNABLE_TO_PREDICT_MESSAGE
    assert "simulated" not in str(body)  # internals are not leaked


def test_validation_runs_before_model_availability(app_without_model):
    res = app_without_model.test_client().post("/api/predict", json={"symptoms": []})
    assert res.status_code == 400
    assert res.get_json()["error"] == EMPTY_INPUT_MESSAGE


def test_red_flag_symptoms_set_urgent(client):
    assert client.post("/api/predict", json={"symptoms": ["chest pain"]}).get_json()["urgent"] is True
    assert client.post("/api/predict", json={"symptoms": ["sneezing"]}).get_json()["urgent"] is False


def test_save_and_fetch_round_trip(client):
    res = client.post("/api/results", json={"symptoms": ["headache", "sensitivity to light", "nausea"]})
    assert res.status_code == 201
    saved = res.get_json()
    assert len(saved["id"]) == 32
    fetched = client.get(f"/api/results/{saved['id']}")
    assert fetched.status_code == 200
    body = fetched.get_json()
    assert body["predictions"] == saved["predictions"]
    assert body["predictions"][0]["condition"] == "Migraine"
    assert body["created_at"]


def test_save_ignores_client_supplied_predictions(client):
    res = client.post("/api/results", json={
        "symptoms": ["skin rash", "itching"],
        "predictions": [{"condition": "Fake", "confidence": 1.0}],
    })
    assert res.get_json()["predictions"][0]["condition"] == "Contact Dermatitis"


def test_save_with_empty_symptoms_is_rejected(client):
    res = client.post("/api/results", json={"symptoms": []})
    assert res.status_code == 400
    assert res.get_json()["error"] == EMPTY_INPUT_MESSAGE


def test_unknown_or_malformed_result_id_is_404(client):
    assert client.get("/api/results/" + "0" * 32).status_code == 404
    assert client.get("/api/results/../../etc").status_code == 404
    assert client.get("/api/results/abc").status_code == 404


def test_oversized_request_is_rejected(client):
    huge = {"symptoms": ["a" * 100] * 1000}
    res = client.post("/api/predict", json=huge)
    assert res.status_code == 413


def test_too_many_symptoms_is_rejected(client):
    res = client.post("/api/predict", json={"symptoms": [f"s{i}" for i in range(config.MAX_SYMPTOMS + 1)]})
    assert res.status_code == 400


def test_symptom_vocabulary_endpoint(client):
    res = client.get("/api/symptoms")
    assert res.status_code == 200
    assert {"id": "fever", "label": "Fever"}.items() <= next(s for s in res.get_json() if s["id"] == "fever").items()


def test_security_headers_present(client):
    res = client.get("/")
    assert "default-src 'self'" in res.headers["Content-Security-Policy"]
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
