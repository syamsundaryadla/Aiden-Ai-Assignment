"""Generate a reproducible mock symptom -> condition dataset.

Each synthetic "patient record" is sampled from a condition's symptom profile in
data/conditions.json. To make the task realistic (and the evaluation meaningful)
the generator deliberately adds noise:

  * every profile symptom is included only with its probability, so core
    symptoms are sometimes missing;
  * each unrelated symptom has a small chance of appearing (comorbidity,
    patient-reporting noise);
  * several conditions overlap heavily (cold / flu / COVID-19, migraine /
    tension headache, gastroenteritis / food poisoning), so a perfect score is
    impossible.

Usage:
    python -m ml.generate_dataset [--samples-per-condition 250] [--seed 42]
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

import config
from app.knowledge import KnowledgeBase, load_knowledge_base

NOISE_PROBABILITY = 0.02  # chance that any unrelated symptom is reported


def generate_records(
    kb: KnowledgeBase,
    samples_per_condition: int,
    seed: int,
    noise_probability: float = NOISE_PROBABILITY,
) -> list[tuple[list[str], str]]:
    """Return a list of (symptom_ids, condition_name) records."""
    rng = np.random.default_rng(seed)
    all_symptoms = kb.symptom_ids
    records: list[tuple[list[str], str]] = []

    for condition in kb.conditions.values():
        profile = condition.profile
        others = [s for s in all_symptoms if s not in profile]
        for _ in range(samples_per_condition):
            present = [s for s, p in profile.items() if rng.random() < p]
            present += [s for s in others if rng.random() < noise_probability]
            if not present:
                # A record with no symptoms is useless; fall back to the most
                # characteristic symptom of the condition.
                present = [max(profile, key=profile.get)]
            records.append((sorted(present), condition.name))

    order = rng.permutation(len(records))
    return [records[i] for i in order]


def write_csv(records: list[tuple[list[str], str]], path=config.DATASET_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")  # LF on every OS: reproducible file bytes
        writer.writerow(["symptoms", "condition"])
        for symptoms, condition in records:
            writer.writerow([";".join(symptoms), condition])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples-per-condition", type=int, default=250)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    kb = load_knowledge_base()
    records = generate_records(kb, args.samples_per_condition, args.seed)
    write_csv(records)
    print(f"Wrote {len(records)} records for {len(kb.conditions)} conditions "
          f"({len(kb.labels)} symptoms) to {config.DATASET_PATH}")


if __name__ == "__main__":
    main()
