"""Validation and normalisation of free-text symptom input.

Each term the user types is mapped to a canonical symptom id:
  1. exact match against an id, label or synonym ("tummy ache" -> abdominal_pain);
  2. otherwise a strict fuzzy match to absorb small typos ("feverr" -> fever);
  3. otherwise it is reported back as unrecognised. Gibberish is never guessed.
"""
from __future__ import annotations

import difflib
import re

import config
from app.errors import EMPTY_INPUT_MESSAGE, ValidationError
from app.knowledge import KnowledgeBase, normalise

FUZZY_CUTOFF = 0.8  # high on purpose: better to say "not recognised" than guess wrong


def parse_symptom_input(raw: object) -> list[str]:
    """Return a de-duplicated list of normalised terms, or raise ValidationError.

    Accepts a comma/semicolon/newline separated string or a list of strings.
    """
    if raw is None:
        raw = []
    elif isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)) or not all(isinstance(item, str) for item in raw):
        raise ValidationError("Symptoms must be text")

    terms: list[str] = []
    for item in raw:
        for part in re.split(r"[,;\n]", item):
            term = normalise(part)
            if len(term) > config.MAX_SYMPTOM_LENGTH:
                raise ValidationError(f"Each symptom must be at most {config.MAX_SYMPTOM_LENGTH} characters")
            if term and term not in terms:
                terms.append(term)

    if not terms:
        raise ValidationError(EMPTY_INPUT_MESSAGE)
    if len(terms) > config.MAX_SYMPTOMS:
        raise ValidationError(f"Please enter no more than {config.MAX_SYMPTOMS} symptoms")
    return terms


def match_symptoms(terms: list[str], kb: KnowledgeBase) -> tuple[list[str], list[str]]:
    """Split terms into (recognised symptom ids, unrecognised terms)."""
    recognised: list[str] = []
    unrecognised: list[str] = []
    for term in terms:
        key = normalise(term)
        sid = kb.aliases.get(key)
        if sid is None:
            close = difflib.get_close_matches(key, kb.aliases, n=1, cutoff=FUZZY_CUTOFF)
            sid = kb.aliases[close[0]] if close else None
        if sid is None:
            unrecognised.append(term)
        elif sid not in recognised:
            recognised.append(sid)
    return recognised, unrecognised
