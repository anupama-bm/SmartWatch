from __future__ import annotations

import json
import logging

from modules.nlp.query_processor import QueryProcessor
from modules.nlp.intent_classifier import IntentClassifier
from modules.nlp.entity_extractor import EntityExtractor

logger = logging.getLogger("smartwatch.nlp.query_to_json")


class QueryToJSONConverter:
    def __init__(self):
        self.processor = QueryProcessor()
        self.classifier = IntentClassifier()
        self.extractor = EntityExtractor()

    def convert(self, query: str) -> dict:
        pq = self.processor.process(query)
        classified = self.classifier.classify(pq)
        entities = self.extractor.extract(pq)
        result = {"intent": classified.intent.value}
        result.update(entities.to_dict())
        logger.debug("Converted query '%s' -> %s", query, result)
        return result

    def convert_to_json_string(self, query: str, indent: int = 2) -> str:
        return json.dumps(self.convert(query), indent=indent)