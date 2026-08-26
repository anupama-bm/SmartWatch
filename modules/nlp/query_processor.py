"""
query_processor.py

Phase 2 - NLP Query Processor for SmartWatch's Natural Language Incident
Search System.

Responsibilities:
    - Accept a raw user query string (e.g. "Show incidents from Camera
      CAM-03 with confidence above 90% today").
    - Process it using spaCy: tokenize, lemmatize, POS-tag, run NER.
    - Normalize the text (lowercase, strip punctuation noise) while
      PRESERVING the original text too, since entity extraction (Phase 4)
      often needs exact casing/formatting (e.g. "CAM-03").
    - Produce a single ProcessedQuery object that intent_classifier.py
      (Phase 3) and entity_extractor.py (Phase 4) both consume, so this
      file is the single shared entry point for the whole NLP pipeline.

This module does NOT do intent classification or entity extraction itself
- it only prepares the query into a structured, spaCy-annotated form for
the next stages to work with. Keeping this separate means intent
classification and entity extraction can each be tested independently
against the same processed query.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
import logging

import spacy
from spacy.tokens import Doc

logger = logging.getLogger("smartwatch.nlp.query_processor")

# Loaded once per process, not per query - spaCy model loading is
# relatively expensive (tens of ms), so this must not run per-request.
_NLP_MODEL_NAME = "en_core_web_sm"


@dataclass
class ProcessedToken:
    text: str
    lemma: str
    pos: str            # part of speech, e.g. NOUN, VERB, NUM
    is_stop: bool
    ent_type: str        # spaCy NER label if any, else ""


@dataclass
class ProcessedQuery:
    raw_text: str                  # exact original user input, untouched
    normalized_text: str           # lowercased, whitespace-collapsed
    tokens: list[ProcessedToken] = field(default_factory=list)
    entities: list[tuple[str, str]] = field(default_factory=list)  # (text, label) from spaCy NER
    numbers: list[float] = field(default_factory=list)  # every numeric value found, e.g. [90.0]
    doc: Doc = field(repr=False, default=None)  # raw spaCy Doc, for downstream modules that need it directly

    def contains_any(self, *keywords: str) -> bool:
        """Convenience: True if any keyword (case-insensitive) appears in the normalized text."""
        return any(kw.lower() in self.normalized_text for kw in keywords)

    def lemmas(self) -> list[str]:
        return [t.lemma for t in self.tokens]


class QueryProcessor:
    """
    Usage:
        processor = QueryProcessor()
        result = processor.process("Show incidents from Camera CAM-03 today")
        print(result.normalized_text)
        print(result.entities)
    """

    def __init__(self, model_name: str = _NLP_MODEL_NAME):
        try:
            self.nlp = spacy.load(model_name)
        except OSError as e:
            logger.error(
                "spaCy model '%s' not found. Install it with: "
                "python -m spacy download %s", model_name, model_name,
            )
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed. "
                f"Run: python -m spacy download {model_name}"
            ) from e
        logger.info("QueryProcessor initialized with model '%s'", model_name)

    def _normalize(self, text: str) -> str:
        """Lowercase + collapse whitespace. Keeps punctuation like % and - intact,
        since entity extraction later relies on patterns like 'CAM-03' and '90%'."""
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        return text.lower()

    def _extract_numbers(self, text: str) -> list[float]:
        """
        Pulls out every standalone numeric value in the query, e.g. from
        "confidence above 90%" -> [90.0], "between 2 PM and 5 PM" -> [2.0, 5.0].
        Downstream entity_extractor.py uses this for confidence/time values.
        """
        matches = re.findall(r"\d+(?:\.\d+)?", text)
        return [float(m) for m in matches]

    def process(self, query: str) -> ProcessedQuery:
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")

        normalized = self._normalize(query)
        doc = self.nlp(normalized)

        tokens = [
            ProcessedToken(
                text=tok.text,
                lemma=tok.lemma_,
                pos=tok.pos_,
                is_stop=tok.is_stop,
                ent_type=tok.ent_type_,
            )
            for tok in doc
        ]

        entities = [(ent.text, ent.label_) for ent in doc.ents]
        numbers = self._extract_numbers(query)

        result = ProcessedQuery(
            raw_text=query,
            normalized_text=normalized,
            tokens=tokens,
            entities=entities,
            numbers=numbers,
            doc=doc,
        )

        logger.debug(
            "Processed query: '%s' -> %d tokens, %d entities, numbers=%s",
            query, len(tokens), len(entities), numbers,
        )
        return result


# --------------------------------------------------------------------------- #
# Example / manual smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    processor = QueryProcessor()

    test_queries = [
        "Show all violence incidents detected today.",
        "Show incidents from Camera CAM-03.",
        "Show incidents with confidence above 90%.",
        "Show incidents between 2 PM and 5 PM.",
        "How many violence incidents occurred today?",
        "Play the latest violence video.",
    ]

    for q in test_queries:
        result = processor.process(q)
        print(f"\nQuery: {q}")
        print(f"  normalized: {result.normalized_text}")
        print(f"  numbers: {result.numbers}")
        print(f"  entities: {result.entities}")
        print(f"  lemmas: {result.lemmas()}")