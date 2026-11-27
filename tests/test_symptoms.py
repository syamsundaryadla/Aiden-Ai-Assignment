import pytest

import config
from app.errors import EMPTY_INPUT_MESSAGE, ValidationError
from app.knowledge import get_knowledge_base
from app.symptoms import match_symptoms, parse_symptom_input


@pytest.mark.parametrize("raw", [None, "", "   ", [], [""], ["  ", ""], " , ; ", "\n"])
def test_empty_input_is_rejected_with_exact_message(raw):
    with pytest.raises(ValidationError) as exc:
        parse_symptom_input(raw)
    assert str(exc.value) == EMPTY_INPUT_MESSAGE


def test_splits_normalises_and_deduplicates():
    assert parse_symptom_input(["Fever, COUGH", "  sore   throat ", "fever"]) == ["fever", "cough", "sore throat"]


def test_rejects_non_string_items():
    with pytest.raises(ValidationError):
        parse_symptom_input(["fever", 42])
    with pytest.raises(ValidationError):
        parse_symptom_input({"symptoms": "fever"})


def test_rejects_overlong_symptom():
    with pytest.raises(ValidationError, match="at most"):
        parse_symptom_input(["x" * (config.MAX_SYMPTOM_LENGTH + 1)])


def test_rejects_too_many_symptoms():
    with pytest.raises(ValidationError, match="no more than"):
        parse_symptom_input([f"symptom {i}" for i in range(config.MAX_SYMPTOMS + 1)])


def test_matches_ids_labels_synonyms_and_typos():
    kb = get_knowledge_base()
    result = match_symptoms(["sore_throat", "Runny nose", "tummy ache", "feverr", "throwing up"], kb)
    assert result.recognised == ["sore_throat", "runny_nose", "abdominal_pain", "fever", "vomiting"]
    assert result.unrecognised == []


def test_gibberish_is_not_force_matched():
    kb = get_knowledge_base()
    result = match_symptoms(["asdfgh", "fever", "purple elephant"], kb)
    assert result.recognised == ["fever"]
    assert result.unrecognised == ["asdfgh", "purple elephant"]


def test_synonyms_of_same_symptom_collapse():
    kb = get_knowledge_base()
    assert match_symptoms(["fever", "high temperature"], kb).recognised == ["fever"]
