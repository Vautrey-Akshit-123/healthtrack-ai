import pytest

from app import create_app
from model import PredictionError, SymptomModel, normalize


@pytest.fixture(scope="module")
def model():
    return SymptomModel()


@pytest.fixture
def client(model, tmp_path, monkeypatch):
    # Save into a temp file so tests never touch your real saved_results.json
    monkeypatch.setattr("app.SAVE_FILE", tmp_path / "saved.json")
    return create_app(model).test_client()


# ---- normalize() ----
def test_normalize_cleans_and_dedupes():
    assert normalize(" Fever,, COUGH ;fever\n") == ["fever", "cough"]


def test_normalize_handles_empty_and_none():
    assert normalize("") == []
    assert normalize(None) == []


# ---- model ----
def test_model_returns_three_scored_conditions(model):
    preds, _ = model.predict("fever, body aches, chills")
    assert len(preds) >= 3
    assert preds[0]["condition"] == "Influenza"
    assert all(0 <= p["confidence"] <= 100 for p in preds)


def test_confidences_sum_to_100_when_all_classes_returned(model):
    preds, _ = model.predict("fever", top_n=20)
    assert abs(sum(p["confidence"] for p in preds) - 100) < 1


def test_unknown_symptoms_are_reported_not_fatal(model):
    preds, unknown = model.predict("fever, blorp")
    assert unknown == ["blorp"] and len(preds) >= 3


def test_no_known_symptoms_raises(model):
    with pytest.raises(PredictionError):
        model.predict("zzz, qqq")


# ---- Requirement 1: validation ----
@pytest.mark.parametrize("value", ["", "   ", ",,,"])
def test_empty_input_shows_validation_error(client, value):
    r = client.post("/predict", data={"symptoms": value})
    assert r.status_code == 400
    assert b"Please enter at least one symptom" in r.data


def test_too_long_input_rejected(client):
    r = client.post("/predict", data={"symptoms": "fever," * 100})
    assert r.status_code == 400
    assert b"too long" in r.data


# ---- Requirements 2 and 3: results page ----
def test_results_page_has_three_conditions(client):
    r = client.post("/predict", data={"symptoms": "headache, nausea"})
    assert r.status_code == 200
    assert r.data.count(b"<b>") >= 3 and b"%" in r.data


# ---- Requirement 4: graceful failure ----
def test_no_prediction_message(client):
    r = client.post("/predict", data={"symptoms": "blorp"})
    assert r.status_code == 422
    assert b"Unable to predict conditions at this time" in r.data


# ---- Security ----
def test_xss_is_escaped(client):
    r = client.post("/predict", data={"symptoms": "<script>alert(1)</script>, fever"})
    assert b"<script>alert(1)" not in r.data


# ---- Save feature ----
def test_save_and_list(client):
    client.post("/save", data={"symptoms": "fever, cough"})
    page = client.get("/saved").data
    assert b"fever, cough" in page and b"IST" in page


def test_save_rejects_invalid_input(client):
    assert client.post("/save", data={"symptoms": ""}).status_code == 400


def test_saved_page_empty_state(client):
    assert b"Nothing saved yet" in client.get("/saved").data


# ---- Timezone ----
def test_pretty_time_converts_utc_to_ist(client):
    fmt = client.application.jinja_env.filters["pretty_time"]
    assert fmt("2026-11-27T14:47:45+00:00") == "27-11-2026 08:17 PM IST"
