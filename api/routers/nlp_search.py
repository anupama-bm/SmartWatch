"""
api/routers/nlp_search.py

Phase 8 - FastAPI API for SmartWatch's Natural Language Incident Search
System.

Wires together the already-built pipeline:
    query_to_json.py   (Phases 2-5: process -> classify -> extract -> JSON)
    sql_generator.py   (Phase 6: JSON -> parameterized SQL)
    query_executor.py  (Phase 7: run SQL -> formatted results)

into a single POST /nlp-search endpoint.

Does NOT modify or duplicate the existing /api/query endpoint
(query_engine.py's keyword+semantic search over the `events` table) --
this is a separate feature targeting the `incidents` table, per the
original project requirement not to touch existing modules.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from modules.database import Database
from modules.nlp.query_to_json import QueryToJSONConverter
from modules.nlp.sql_generator import SQLGenerator, CameraResolver
from modules.nlp.query_executor import QueryExecutor

logger = logging.getLogger("smartwatch.api.nlp_search")

router = APIRouter(tags=["nlp-search"])


class NLPSearchRequest(BaseModel):
    query: str


# ------------------------------------------------------------------ #
# Lazy singletons -- mirrors the pattern used throughout
# modules/analysis_engine.py (_get_p2_detector, _get_p3_detector, etc.)
# so importing this router has no startup cost, and spaCy/the DB
# connection are only initialized on first real use.
# ------------------------------------------------------------------ #

_converter: QueryToJSONConverter | None = None
_generator: SQLGenerator | None = None
_executor: QueryExecutor | None = None


def _get_converter() -> QueryToJSONConverter:
    global _converter
    if _converter is None:
        _converter = QueryToJSONConverter()
    return _converter


def _get_generator() -> SQLGenerator:
    global _generator
    if _generator is None:
        db = Database(db_path="smartwatch.db")
        _generator = SQLGenerator(camera_resolver=CameraResolver(database=db))
    return _generator


def _get_executor() -> QueryExecutor:
    global _executor
    if _executor is None:
        db = Database(db_path="smartwatch.db")
        _executor = QueryExecutor(db)
    return _executor


@router.post("/api/nlp-search")
async def nlp_search(request: NLPSearchRequest) -> dict:
    """
    Natural-language incident search.

    Input:  {"query": "Show all violence incidents today."}
    Output: {"results": [...], "count": ..., "intent": ..., "query_json": ...}

    Errors (e.g. spaCy model missing, malformed query) return a 200 with
    an empty result set + "error" field rather than a 500, so a single
    bad/unsupported query doesn't break the frontend's search UI --
    matching the fail-soft pattern used throughout analysis_engine.py.
    """
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        query_json = _get_converter().convert(query_text)
    except Exception as exc:
        logger.warning(f"NLP query processing failed for '{query_text}': {exc}")
        return {
            "results": [], "count": 0, "intent": None, "query_json": None,
            "error": f"Could not process query: {exc}",
        }

    try:
        generated = _get_generator().generate(query_json)
        result = _get_executor().execute(generated, intent=query_json["intent"])
    except Exception as exc:
        logger.warning(f"NLP query execution failed for '{query_text}' -> {query_json}: {exc}")
        return {
            "results": [], "count": 0, "intent": query_json.get("intent"),
            "query_json": query_json, "error": f"Query execution failed: {exc}",
        }

    response = result.to_dict()
    response["query_json"] = query_json
    logger.info(
        f"NLP search: '{query_text}' -> intent={query_json['intent']} "
        f"-> {response.get('count', 0)} result(s)"
    )
    return response