from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional
import logging

from modules.nlp.query_processor import ProcessedQuery

logger = logging.getLogger("smartwatch.nlp.entity_extractor")

_MONTH_FULL = {name.lower(): idx for idx, name in enumerate(calendar.month_name) if name}
_MONTH_ABBR = {name.lower(): idx for idx, name in enumerate(calendar.month_abbr) if name}

_ABSOLUTE_DATE_DAY_FIRST_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-zA-Z]+)\.?\s*(\d{4})?\b"
)
_ABSOLUTE_DATE_MONTH_FIRST_RE = re.compile(
    r"\b([a-zA-Z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})?\b"
)

_CAMERA_ID_RE = re.compile(r"\bcam[-\s]?(\d+)\b", re.IGNORECASE)
_INCIDENT_ID_RE = re.compile(r"\bincident\s*(?:id)?\s*#?\s*(\d+)\b", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_SEVERITY_RE = re.compile(
    r"\b(critical|high|medium|low)\b(?=\s*severity)|severity\s*(?:of|:)?\s*(critical|high|medium|low)\b",
    re.IGNORECASE,
)
_TIME_TOKEN = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)"
_TIME_RANGE_RE = re.compile(rf"between\s+{_TIME_TOKEN}\s+and\s+{_TIME_TOKEN}", re.IGNORECASE)
_SINGLE_TIME_RE = re.compile(rf"\bat\s+{_TIME_TOKEN}", re.IGNORECASE)


@dataclass
class ExtractedEntities:
    camera_id: Optional[str] = None
    incident_id: Optional[int] = None
    confidence: Optional[float] = None
    severity: Optional[str] = None
    date: Optional[str] = None
    time_range: Optional[tuple] = None
    single_time: Optional[str] = None
    is_statistics_request: bool = False
    is_video_request: bool = False
    is_screenshot_request: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.time_range:
            d["time_range"] = {"start": self.time_range[0], "end": self.time_range[1]}
        return {k: v for k, v in d.items() if v not in (None, False)}


class EntityExtractor:
    def extract(self, pq: ProcessedQuery) -> ExtractedEntities:
        raw = pq.raw_text
        entities = ExtractedEntities()

        cam_match = _CAMERA_ID_RE.search(raw)
        working_text = raw
        if cam_match:
            entities.camera_id = f"CAM-{cam_match.group(1).zfill(2)}"
            working_text = raw[: cam_match.start()] + raw[cam_match.end():]
            logger.debug("Stripped camera ID span '%s' before further extraction", cam_match.group(0))

        inc_match = _INCIDENT_ID_RE.search(working_text)
        if inc_match:
            entities.incident_id = int(inc_match.group(1))

        conf_match = _CONFIDENCE_RE.search(working_text)
        if conf_match:
            entities.confidence = float(conf_match.group(1))

        sev_match = _SEVERITY_RE.search(working_text)
        if sev_match:
            entities.severity = (sev_match.group(1) or sev_match.group(2)).lower()

        range_match = _TIME_RANGE_RE.search(working_text)
        if range_match:
            start = self._to_24hr(range_match.group(1))
            end = self._to_24hr(range_match.group(2))
            if start and end:
                entities.time_range = (start, end)
        else:
            single_match = _SINGLE_TIME_RE.search(working_text)
            if single_match:
                t = self._to_24hr(single_match.group(1))
                if t:
                    entities.single_time = t

        normalized = pq.normalized_text
        if "yesterday" in normalized:
            entities.date = "yesterday"
        elif "last 24 hours" in normalized:
            entities.date = "last_24_hours"
        elif "last week" in normalized:
            entities.date = "last_week"
        elif "this week" in normalized or normalized.count("week"):
            entities.date = "this_week"
        elif "last month" in normalized:
            entities.date = "last_month"
        elif "this month" in normalized or "month" in normalized:
            entities.date = "this_month"
        elif "today" in normalized:
            entities.date = "today"
        else:
            # Try an explicit calendar date in the raw text first (e.g.
            # "24 august", "august 24", "24 august 2026") -- more reliable
            # than depending on spaCy's DATE NER, which can miss these on
            # lowercased/normalized text. Falls back to the spaCy DATE
            # entity (also re-parsed) if the regex finds nothing.
            absolute = self._parse_absolute_date(raw)
            if absolute:
                entities.date = absolute
            elif any(label == "DATE" for _, label in pq.entities):
                date_ent = next(text for text, label in pq.entities if label == "DATE")
                entities.date = self._parse_absolute_date(date_ent) or date_ent

        entities.is_statistics_request = pq.contains_any(
            "statistic", "statistics", "stats", "how many", "total incidents", "average"
        )
        entities.is_video_request = pq.contains_any("play", "video", "clip", "footage", "download")
        entities.is_screenshot_request = pq.contains_any(
            "screenshot", "image", "photo", "snapshot", "picture"
        )

        logger.debug("Extracted entities for '%s': %s", raw, entities.to_dict())
        return entities

    @staticmethod
    def _to_24hr(time_str: str) -> Optional[str]:
        time_str = time_str.strip().lower()
        m = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", time_str)
        if not m:
            return None
        hour = int(m.group(1))
        minute = int(m.group(2)) if m.group(2) else 0
        meridiem = m.group(3)
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return f"{hour:02d}:{minute:02d}"

    @staticmethod
    def _parse_absolute_date(text: str) -> Optional[str]:
        """Parse an explicit calendar date out of free text, e.g.
        "24 august", "24th august 2026", "august 24", "aug 24" ->
        "2026-08-24" (ISO date string). Returns None if nothing matches.
        Year defaults to the current year when not specified.
        """
        t = text.lower().strip()

        m = _ABSOLUTE_DATE_DAY_FIRST_RE.search(t)
        if m:
            day_str, month_name, year_str = m.groups()
        else:
            m = _ABSOLUTE_DATE_MONTH_FIRST_RE.search(t)
            if not m:
                return None
            month_name, day_str, year_str = m.groups()

        month = _MONTH_FULL.get(month_name) or _MONTH_ABBR.get(month_name[:3])
        if not month:
            return None

        year = int(year_str) if year_str else datetime.now().year
        try:
            return datetime(year, month, int(day_str)).strftime("%Y-%m-%d")
        except ValueError:
            return None