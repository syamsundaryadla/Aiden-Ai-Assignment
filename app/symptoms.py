"""Parsing, validation and normalisation of free-text symptom input.

Users type symptoms in their own words ("tummy ache", "feverr"), so each term is
mapped to a canonical symptom id in three steps:
  1. exact match against the id, label or any synonym (case/space-insensitive);
  2. fuzzy match (difflib) with a strict cutoff to absorb small typos;
  3. otherwise the term is reported back as unrecognised. Gibberish is never
     silently mapped to a symptom.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import config
from app.errors import EMPTY_INPUT_MESSAGE, ValidationError
from app.knowledge import KnowledgeBase

FUZZY_CUTOFF = 0.8  # high on purpose: better to say "not recognised" than guess wrong
_WHITESPACE = re.compile(r"\s+")
_SPLIT = re.compile(r"[,;\n]")


def _normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text.replace("_", " ").replace("-", " ")).strip().lower()


def parse_symptom_input(raw: object) -> list[str]:
    """Validate raw user input and return a de-duplicated list of terms.

    Accepts a list of strings or a single comma/semicolon/newline separated
    string. Raises ValidationError with a user-facing message.
    """
    if raw is None:
        items: list = []
    elif isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValidationError("Symptoms must be a list of text values")

    terms: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValidationError("Symptoms must be a list of text values")
        for part in _SPLIT.split(item):
            term = _normalise(part)
            if not term:
                continue
            if len(term) > config.MAX_SYMPTOM_LENGTH:
                raise ValidationError(
                    f"Each symptom must be at most {config.MAX_SYMPTOM_LENGTH} characters"
                )
            if term not in terms:
                terms.append(term)

    if not terms:
        raise ValidationError(EMPTY_INPUT_MESSAGE)
    if len(terms) > config.MAX_SYMPTOMS:
        raise ValidationError(f"Please enter no more than {config.MAX_SYMPTOMS} symptoms")
    return terms


@dataclass(frozen=True)
class MatchResult:
    recognised: list[str]  # canonical symptom ids, in input order, unique
    unrecognised: list[str]  # original terms we could not map


@lru_cache(maxsize=4)
def _lookup_table(kb: KnowledgeBase) -> dict[str, str]:
    """Map every normalised alias (id, label, synonyms) to its symptom id."""
    table: dict[str, str] = {}
    for sid, symptom in kb.symptoms.items():
        for alias in (sid, symptom.label, *symptom.synonyms):
            table.setdefault(_normalise(alias), sid)
    return table


def match_symptoms(terms: Iterable[str], kb: KnowledgeBase) -> MatchResult:
    table = _lookup_table(kb)
    aliases = list(table)
    recognised: list[str] = []
    unrecognised: list[str] = []
    for term in terms:
        key = _normalise(term)
        sid = table.get(key)
        if sid is None:
            close = difflib.get_close_matches(key, aliases, n=1, cutoff=FUZZY_CUTOFF)
            sid = table[close[0]] if close else None
        if sid is None:
            unrecognised.append(term)
        elif sid not in recognised:
            recognised.append(sid)
    return MatchResult(recognised=recognised, unrecognised=unrecognised)
