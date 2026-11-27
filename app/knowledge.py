"""Loading and validation of the mock medical knowledge base (data/conditions.json).

The knowledge base is the single source of truth for:
  * the symptom vocabulary (canonical ids, display labels, synonyms), and
  * the per-condition symptom profiles used to generate the mock dataset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import config


@dataclass(frozen=True)
class Symptom:
    id: str
    label: str
    synonyms: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Condition:
    name: str
    description: str
    profile: dict[str, float]  # symptom id -> P(symptom | condition)


@dataclass(frozen=True, eq=False)  # identity hash: lets it key caches
class KnowledgeBase:
    symptoms: dict[str, Symptom]
    conditions: tuple[Condition, ...]

    @property
    def symptom_ids(self) -> list[str]:
        """Symptom ids in a stable order; this order defines the model's feature columns."""
        return sorted(self.symptoms)

    def condition(self, name: str) -> Condition | None:
        return next((c for c in self.conditions if c.name == name), None)


def load_knowledge_base(path: Path = config.CONDITIONS_PATH) -> KnowledgeBase:
    """Parse and validate the knowledge base JSON file.

    Raises ValueError if a condition references an unknown symptom or has an
    out-of-range probability, so data mistakes fail loudly at build time.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    symptoms = {
        sid: Symptom(id=sid, label=spec["label"], synonyms=tuple(spec.get("synonyms", [])))
        for sid, spec in raw["symptoms"].items()
    }

    conditions = []
    for spec in raw["conditions"]:
        profile = dict(spec["symptoms"])
        unknown = set(profile) - set(symptoms)
        if unknown:
            raise ValueError(f"Condition {spec['name']!r} references unknown symptoms: {sorted(unknown)}")
        bad = {s: p for s, p in profile.items() if not 0.0 < p <= 1.0}
        if bad:
            raise ValueError(f"Condition {spec['name']!r} has invalid probabilities: {bad}")
        conditions.append(Condition(name=spec["name"], description=spec["description"], profile=profile))

    return KnowledgeBase(symptoms=symptoms, conditions=tuple(conditions))


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    """Process-wide cached knowledge base."""
    return load_knowledge_base()
