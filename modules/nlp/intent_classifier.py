from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging

from modules.nlp.query_processor import ProcessedQuery

logger = logging.getLogger("smartwatch.nlp.intent_classifier")


class Intent(str, Enum):
    GET_INCIDENTS = "GET_INCIDENTS"
    GET_VIDEO = "GET_VIDEO"
    GET_SCREENSHOT = "GET_SCREENSHOT"
    GET_CAMERA_STATUS = "GET_CAMERA_STATUS"
    GET_STATISTICS = "GET_STATISTICS"
    GET_PERFORMANCE_REPORT = "GET_PERFORMANCE_REPORT"
    GET_HIGH_CONFIDENCE_INCIDENTS = "GET_HIGH_CONFIDENCE_INCIDENTS"
    GET_SEVERITY_INCIDENTS = "GET_SEVERITY_INCIDENTS"
    GET_TODAY_INCIDENTS = "GET_TODAY_INCIDENTS"
    GET_WEEKLY_INCIDENTS = "GET_WEEKLY_INCIDENTS"
    GET_MONTHLY_INCIDENTS = "GET_MONTHLY_INCIDENTS"


@dataclass
class ClassifiedIntent:
    intent: Intent
    matched_rule: str
    confidence: float


class IntentClassifier:
    def classify(self, pq: ProcessedQuery) -> ClassifiedIntent:
        if pq.contains_any("play", "video", "clip", "footage", "watch") and \
           pq.contains_any("play", "watch", "download", "latest"):
            return ClassifiedIntent(Intent.GET_VIDEO, "video_keywords", 1.0)

        if pq.contains_any("screenshot", "image", "photo", "snapshot", "picture"):
            return ClassifiedIntent(Intent.GET_SCREENSHOT, "screenshot_keywords", 1.0)

        if (pq.contains_any("camera") and pq.contains_any("status")) or \
           pq.contains_any("camera online", "camera offline", "is camera", "cameras online", "cameras offline"):
            return ClassifiedIntent(Intent.GET_CAMERA_STATUS, "camera_status_keywords", 1.0)

        if pq.contains_any("performance", "fps", "latency", "false positive",
                            "detection speed", "accuracy report"):
            return ClassifiedIntent(Intent.GET_PERFORMANCE_REPORT, "performance_keywords", 1.0)

        if pq.contains_any("statistic", "statistics", "stats", "how many",
                            "total incidents", "count", "average"):
            return ClassifiedIntent(Intent.GET_STATISTICS, "statistics_keywords", 1.0)

        if pq.contains_any("confidence") and len(pq.numbers) > 0:
            return ClassifiedIntent(Intent.GET_HIGH_CONFIDENCE_INCIDENTS, "confidence_with_number", 1.0)

        if pq.contains_any("severity", "high severity", "medium severity",
                            "low severity", "critical"):
            return ClassifiedIntent(Intent.GET_SEVERITY_INCIDENTS, "severity_keywords", 1.0)

        if pq.contains_any("week", "weekly", "last week", "this week"):
            return ClassifiedIntent(Intent.GET_WEEKLY_INCIDENTS, "weekly_keywords", 1.0)

        if pq.contains_any("month", "monthly", "last month", "this month"):
            return ClassifiedIntent(Intent.GET_MONTHLY_INCIDENTS, "monthly_keywords", 1.0)

        if pq.contains_any("today", "yesterday", "last 24 hours", "this morning",
                            "this afternoon", "this evening") or \
           any(label == "DATE" for _, label in pq.entities):
            return ClassifiedIntent(Intent.GET_TODAY_INCIDENTS, "today_keywords_or_date_entity", 0.9)

        logger.debug("No specific intent keywords matched for query: '%s' - defaulting to GET_INCIDENTS", pq.raw_text)
        return ClassifiedIntent(Intent.GET_INCIDENTS, "default_fallback", 0.5)