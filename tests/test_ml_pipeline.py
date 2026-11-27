"""Tests for the dataset generator, training helpers and saved artifacts."""
import json

import joblib

import config
from app.knowledge import get_knowledge_base
from ml.generate_dataset import generate_records
from ml.train import encode, load_dataset


def test_generator_is_deterministic_and_valid():
    kb = get_knowledge_base()
    a = generate_records(kb, samples_per_condition=20, seed=7)
    b = generate_records(kb, samples_per_condition=20, seed=7)
    assert a == b
    assert len(a) == 20 * len(kb.conditions)
    valid = set(kb.symptom_ids)
    assert all(symptoms and set(symptoms) <= valid for symptoms, _ in a)


def test_encode_produces_multi_hot_rows():
    X = encode([["b"], ["a", "c"]], ["a", "b", "c"])
    assert X.tolist() == [[0, 1, 0], [1, 0, 1]]


def test_committed_dataset_matches_knowledge_base():
    records, labels = load_dataset()
    kb = get_knowledge_base()
    assert set(labels) == {c.name for c in kb.conditions}
    assert all(set(r) <= set(kb.symptom_ids) for r in records)


def test_saved_model_matches_vocabulary_and_metrics_are_sane():
    artifact = joblib.load(config.MODEL_PATH)
    assert artifact["symptom_ids"] == get_knowledge_base().symptom_ids
    metrics = json.loads(config.METRICS_PATH.read_text())
    assert metrics["selected_model"] == artifact["model_name"]
    assert metrics["held_out_test"]["top3_accuracy"] > 0.9
