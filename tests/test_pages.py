"""Server-rendered page tests: the flows a user goes through in the browser."""
import re

from app.errors import EMPTY_INPUT_MESSAGE, UNABLE_TO_PREDICT_MESSAGE


def _confidences(html: str) -> list[str]:
    return re.findall(r'<span class="confidence">([^<]+)</span>', html)


def test_home_page_renders_form(client):
    res = client.get("/")
    html = res.get_data(as_text=True)
    assert res.status_code == 200
    assert 'id="symptom-form"' in html
    assert "novalidate" in html  # browser validation must not replace our message
    assert " required" not in html


def test_submitting_without_symptoms_shows_error(client):
    res = client.post("/predict", data={"symptoms_text": ""})
    assert res.status_code == 400
    assert EMPTY_INPUT_MESSAGE in res.get_data(as_text=True)


def test_results_page_shows_at_least_three_conditions_with_scores(client):
    res = client.post("/predict", data={"symptoms": ["Fever", "Cough"], "symptoms_text": "body aches"})
    html = res.get_data(as_text=True)
    assert res.status_code == 200
    scores = _confidences(html)
    assert len(scores) >= 3
    assert all(s.endswith("%") for s in scores)
    assert "Save results" in html


def test_unrecognised_input_shows_unable_message(client):
    res = client.post("/predict", data={"symptoms_text": "asdfgh"})
    assert res.status_code == 422
    assert UNABLE_TO_PREDICT_MESSAGE in res.get_data(as_text=True)


def test_missing_model_shows_unable_message(app_without_model):
    res = app_without_model.test_client().post("/predict", data={"symptoms_text": "fever"})
    assert res.status_code == 503
    assert UNABLE_TO_PREDICT_MESSAGE in res.get_data(as_text=True)


def test_crashing_model_shows_unable_message(broken_client):
    res = broken_client.post("/predict", data={"symptoms_text": "fever"})
    assert UNABLE_TO_PREDICT_MESSAGE in res.get_data(as_text=True)


def test_save_redirects_to_shareable_page(client):
    res = client.post("/results", data={"symptoms": ["fever", "cough"]})
    assert res.status_code == 303
    location = res.headers["Location"]
    assert re.fullmatch(r"/results/[0-9a-f]{32}", location)

    page = client.get(location)
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    assert "Results saved" in html
    assert len(_confidences(html)) >= 3


def test_user_input_is_html_escaped(client):
    res = client.post("/predict", data={"symptoms_text": "fever, <script>alert(1)</script>"})
    html = res.get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_unknown_saved_result_shows_friendly_404(client):
    res = client.get("/results/" + "f" * 32)
    assert res.status_code == 404
    assert "couldn" in res.get_data(as_text=True)
