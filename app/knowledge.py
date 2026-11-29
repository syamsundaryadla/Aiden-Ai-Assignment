"""Loads and validates the mock medical knowledge base (data/conditions.json).

It is the single source of truth for the symptom vocabulary (labels and
synonyms) and for the condition profiles used to generate the mock dataset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import config


def normalise(text: str) -> str:
    """Lower-case, treat '_' and '-' as spaces, collapse whitespace."""
    return " ".join(text.replace("_", " ").replace("-", " ").lower().split())


@dataclass(frozen=True)
class Condition:
    name: str
    description: str
    profile: dict[str, float]  # symptom id -> P(symptom | condition)


@dataclass(frozen=True)
class KnowledgeBase:
    labels: dict[str, str]  # symptom id -> display label
    aliases: dict[str, str]  # normalised id/label/synonym -> symptom id
    conditions: dict[str, Condition]  # name -> condition

    @property
    def symptom_ids(self) -> list[str]:
        """Sorted symptom ids; this order defines the model's feature columns."""
        return sorted(self.labels)


def load_knowledge_base(path: Path = config.CONDITIONS_PATH) -> KnowledgeBase:
    """Parse the JSON file, failing loudly on unknown symptoms or bad probabilities."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    labels, aliases = {}, {}
    for sid, spec in raw["symptoms"].items():
        labels[sid] = spec["label"]
        for alias in (sid, spec["label"], *spec.get("synonyms", [])):
            aliases.setdefault(normalise(alias), sid)

    conditions = {}
    for spec in raw["conditions"]:
        profile = spec["symptoms"]
        unknown = set(profile) - set(labels)
        if unknown:
            raise ValueError(f"{spec['name']!r} references unknown symptoms: {sorted(unknown)}")
        if not all(0.0 < p <= 1.0 for p in profile.values()):
            raise ValueError(f"{spec['name']!r} has a probability outside (0, 1]")
        conditions[spec["name"]] = Condition(spec["name"], spec["description"], profile)

    return KnowledgeBase(labels=labels, aliases=aliases, conditions=conditions)


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    """Process-wide cached knowledge base."""
    return load_knowledge_base()
