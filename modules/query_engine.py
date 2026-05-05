"""
SmartWatch Query Engine
Natural language search: keyword + FAISS semantic retrieval
Voice query via Whisper (local)
"""

import json
import os
import threading
from typing import List, Optional, Dict, Any
from datetime import datetime
from loguru import logger

from db.schema import get_db_sync


class QueryEngine:
    """NL event search with keyword + semantic FAISS retrieval."""

    def __init__(self):
        self._faiss_index = None
        self._faiss_meta: List[int] = []  # event_id list aligned to FAISS index
        self._encoder = None
        self._lock = threading.Lock()
        self._index_path = "data/faiss_events.index"
        self._meta_path = "data/faiss_meta.json"
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("SentenceTransformer loaded for semantic search")
        except Exception as e:
            logger.warning(f"SentenceTransformer not available: {e}")

        try:
            import faiss
            if os.path.exists(self._index_path):
                self._faiss_index = faiss.read_index(self._index_path)
                with open(self._meta_path) as f:
                    self._faiss_meta = json.load(f)
                logger.info(f"FAISS index loaded: {self._faiss_index.ntotal} vectors")
            else:
                self._faiss_index = faiss.IndexFlatL2(384)  # all-MiniLM-L6-v2 = 384d
        except Exception as e:
            logger.warning(f"FAISS not available: {e}")

        self._loaded = True

    def index_event(self, event_id: int, event: dict) -> None:
        """Add event to FAISS index."""
        self._load()
        if self._encoder is None or self._faiss_index is None:
            return
        try:
            import faiss
            import numpy as np
            text = self._event_to_text(event)
            embedding = self._encoder.encode([text])[0].astype("float32")
            with self._lock:
                self._faiss_index.add(embedding.reshape(1, -1))
                self._faiss_meta.append(event_id)
                # Persist periodically
                if len(self._faiss_meta) % 50 == 0:
                    self._save_index()
        except Exception as e:
            logger.warning(f"FAISS index error: {e}")

    def _save_index(self):
        try:
            import faiss, os
            os.makedirs("data", exist_ok=True)
            faiss.write_index(self._faiss_index, self._index_path)
            with open(self._meta_path, "w") as f:
                json.dump(self._faiss_meta, f)
        except Exception as e:
            logger.warning(f"FAISS save error: {e}")

    def _event_to_text(self, event: dict) -> str:
        parts = [
            event.get("event_type", ""),
            event.get("zone_name", ""),
            event.get("entity_label", ""),
            event.get("cam_id", ""),
            event.get("severity", ""),
            event.get("risk_reason", ""),
        ]
        return " ".join(p for p in parts if p)

    def search(
        self,
        query: str,
        limit: int = 20,
        cam_id: Optional[str] = None,
        severity: Optional[str] = None,
        event_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search events using keyword + semantic matching.
        Returns merged, deduplicated results.
        """
        self._load()
        keyword_ids = self._keyword_search(query, cam_id, severity, event_type, date_from, date_to)
        semantic_ids = self._semantic_search(query, top_k=50)

        # Merge and rank: keyword hits ranked first, then semantic
        seen = set()
        ranked_ids = []
        for eid in keyword_ids:
            if eid not in seen:
                seen.add(eid)
                ranked_ids.append(eid)
        for eid in semantic_ids:
            if eid not in seen:
                seen.add(eid)
                ranked_ids.append(eid)

        ranked_ids = ranked_ids[:limit]

        if not ranked_ids:
            return {"results": [], "total": 0, "query": query}

        events = self._fetch_events_by_ids(ranked_ids)
        return {
            "results": events,
            "total": len(events),
            "query": query,
            "keyword_hits": len(keyword_ids),
            "semantic_hits": len(semantic_ids),
        }

    def _keyword_search(
        self,
        query: str,
        cam_id, severity, event_type, date_from, date_to
    ) -> List[int]:
        conn = get_db_sync()
        conditions = []
        params = []

        # Full-text search across text fields
        terms = query.lower().split()
        text_conditions = []
        for term in terms:
            text_conditions.append(
                "(lower(event_type) LIKE ? OR lower(zone_name) LIKE ? OR "
                "lower(entity_label) LIKE ? OR lower(risk_reason) LIKE ?)"
            )
            like = f"%{term}%"
            params.extend([like, like, like, like])
        if text_conditions:
            conditions.append("(" + " AND ".join(text_conditions) + ")")

        if cam_id:
            conditions.append("cam_id = ?")
            params.append(cam_id)
        if severity:
            conditions.append("severity = ?")
            params.append(severity)
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if date_from:
            conditions.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("timestamp <= ?")
            params.append(date_to)

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        try:
            cur = conn.execute(
                f"SELECT id FROM events {where} ORDER BY timestamp DESC LIMIT 200",
                params,
            )
            rows = cur.fetchall()
            conn.close()
            return [r[0] for r in rows]
        except Exception as e:
            logger.error(f"Keyword search error: {e}")
            conn.close()
            return []

    def _semantic_search(self, query: str, top_k: int = 50) -> List[int]:
        if self._encoder is None or self._faiss_index is None:
            return []
        if self._faiss_index.ntotal == 0:
            return []
        try:
            import numpy as np
            q_emb = self._encoder.encode([query])[0].astype("float32").reshape(1, -1)
            k = min(top_k, self._faiss_index.ntotal)
            _, indices = self._faiss_index.search(q_emb, k)
            result = []
            for idx in indices[0]:
                if 0 <= idx < len(self._faiss_meta):
                    result.append(self._faiss_meta[idx])
            return result
        except Exception as e:
            logger.warning(f"FAISS search error: {e}")
            return []

    def _fetch_events_by_ids(self, event_ids: List[int]) -> List[dict]:
        if not event_ids:
            return []
        conn = get_db_sync()
        placeholders = ",".join("?" * len(event_ids))
        try:
            cur = conn.execute(
                f"SELECT * FROM events WHERE id IN ({placeholders})",
                event_ids,
            )
            rows = cur.fetchall()
            conn.close()
            id_to_row = {r["id"]: dict(r) for r in rows}
            return [id_to_row[eid] for eid in event_ids if eid in id_to_row]
        except Exception as e:
            logger.error(f"Fetch events error: {e}")
            conn.close()
            return []


class VoiceQueryHandler:
    """OpenAI Whisper (local) speech-to-text for hands-free querying."""

    def __init__(self):
        self._model = None
        self._model_size = None

    def _load(self, model_size: str = "base"):
        if self._model is not None and self._model_size == model_size:
            return
        try:
            import whisper
            self._model = whisper.load_model(model_size)
            self._model_size = model_size
            logger.info(f"Whisper model loaded: {model_size}")
        except Exception as e:
            logger.warning(f"Whisper not available: {e}")

    def transcribe(self, audio_path: str, model_size: str = "base") -> Optional[str]:
        self._load(model_size)
        if self._model is None:
            return None
        try:
            result = self._model.transcribe(audio_path, language="en", fp16=False)
            return result.get("text", "").strip()
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return None

    def transcribe_bytes(self, audio_bytes: bytes, model_size: str = "base") -> Optional[str]:
        """Transcribe from raw audio bytes (WAV)."""
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            result = self.transcribe(tmp_path, model_size)
            return result
        finally:
            os.unlink(tmp_path)


class RuleParser:
    """Natural language alert rule parser."""

    def __init__(self):
        self._nlp = None

    def _load_nlp(self):
        if self._nlp is not None:
            return
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        except Exception:
            try:
                import spacy
                from spacy.cli import download
                download("en_core_web_sm")
                self._nlp = spacy.load("en_core_web_sm")
            except Exception as e:
                logger.warning(f"spaCy not available: {e}")

    def parse(self, raw_text: str) -> dict:
        """
        Parse plain-English rule text into structured rule dict.
        Example: "Alert if unknown person in restricted_room for more than 2 minutes after 10pm"
        """
        text_lower = raw_text.lower()
        rule = {
            "raw_text": raw_text,
            "entity_type": None,
            "zone_name": None,
            "time_start": None,
            "time_end": None,
            "threshold": None,
            "duration_secs": None,
            "enabled": True,
        }

        # Entity type
        for et in ["unknown", "visitor", "employee", "resident", "owner", "vehicle"]:
            if et in text_lower:
                rule["entity_type"] = et
                break

        # Zone name (look for known zones)
        from core.config import get_config
        cfg = get_config()
        zones = [z["name"] for z in cfg.get("zones", [])]
        for zone in zones:
            if zone.lower() in text_lower:
                rule["zone_name"] = zone
                break

        # Duration
        import re
        dur_match = re.search(r"(\d+)\s*(minute|min|second|sec|hour)", text_lower)
        if dur_match:
            val = int(dur_match.group(1))
            unit = dur_match.group(2)
            if "hour" in unit:
                rule["duration_secs"] = val * 3600
            elif "min" in unit:
                rule["duration_secs"] = val * 60
            else:
                rule["duration_secs"] = val

        # Time range
        time_match = re.findall(r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text_lower)
        if len(time_match) >= 2:
            rule["time_start"] = time_match[0]
            rule["time_end"] = time_match[1]
        elif len(time_match) == 1:
            if "after" in text_lower:
                rule["time_start"] = time_match[0]
            elif "before" in text_lower:
                rule["time_end"] = time_match[0]

        # Confidence threshold
        thresh_match = re.search(r"confidence\s*[><=]+\s*(0\.\d+|\d+%)", text_lower)
        if thresh_match:
            val = thresh_match.group(1).replace("%", "")
            rule["threshold"] = float(val) / (100 if "%" in thresh_match.group(1) else 1)

        return rule

    def save_rule(self, rule: dict) -> int:
        conn = get_db_sync()
        now = datetime.now().isoformat()
        try:
            cur = conn.execute(
                """INSERT INTO rules
                   (raw_text, entity_type, zone_name, time_start, time_end,
                    threshold, duration_secs, enabled, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    rule["raw_text"], rule.get("entity_type"),
                    rule.get("zone_name"), rule.get("time_start"),
                    rule.get("time_end"), rule.get("threshold"),
                    rule.get("duration_secs"), int(rule.get("enabled", True)), now,
                ),
            )
            rule_id = cur.lastrowid
            conn.commit()
            conn.close()
            return rule_id
        except Exception as e:
            conn.close()
            raise e

    def get_rules(self) -> List[dict]:
        conn = get_db_sync()
        cur = conn.execute("SELECT * FROM rules ORDER BY id DESC")
        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def toggle_rule(self, rule_id: int, enabled: bool) -> bool:
        conn = get_db_sync()
        conn.execute("UPDATE rules SET enabled = ? WHERE id = ?", (int(enabled), rule_id))
        conn.commit()
        conn.close()
        return True

    def delete_rule(self, rule_id: int) -> bool:
        conn = get_db_sync()
        conn.execute("DELETE FROM rules WHERE id = ?", (rule_id,))
        conn.commit()
        conn.close()
        return True


# Singletons
_query_engine: Optional[QueryEngine] = None
_voice_handler: Optional[VoiceQueryHandler] = None
_rule_parser: Optional[RuleParser] = None


def get_query_engine() -> QueryEngine:
    global _query_engine
    if _query_engine is None:
        _query_engine = QueryEngine()
    return _query_engine


def get_voice_handler() -> VoiceQueryHandler:
    global _voice_handler
    if _voice_handler is None:
        _voice_handler = VoiceQueryHandler()
    return _voice_handler


def get_rule_parser() -> RuleParser:
    global _rule_parser
    if _rule_parser is None:
        _rule_parser = RuleParser()
    return _rule_parser
