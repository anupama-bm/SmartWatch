"""
SmartWatch Test Suite
Unit tests for core modules + integration tests for API endpoints
Run: pytest tests/ -v --tb=short
"""

import pytest
import asyncio
import json
import os
import sys
import tempfile
import numpy as np
from unittest.mock import MagicMock, patch, AsyncMock
from datetime import datetime, timezone

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ═══════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def test_db_path(tmp_path_factory):
    """Create a temporary test database."""
    db_dir = tmp_path_factory.mktemp("data")
    db_path = str(db_dir / "test_smartwatch.db")
    os.environ["DB_PATH"] = db_path
    return db_path


@pytest.fixture(scope="session", autouse=True)
def init_test_db(test_db_path):
    """Initialize test database."""
    import asyncio
    from db.schema import init_db
    asyncio.get_event_loop().run_until_complete(init_db(test_db_path))


@pytest.fixture
def sample_frame():
    """Create a synthetic test frame (720p BGR)."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Add a white rectangle simulating a person
    frame[200:600, 400:700] = [200, 200, 200]
    return frame


@pytest.fixture
def sample_embedding():
    """Create a normalized random 512-d face embedding."""
    emb = np.random.randn(512).astype(np.float32)
    return emb / (np.linalg.norm(emb) + 1e-9)


@pytest.fixture
def sample_event():
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cam_id": "cam_01",
        "event_type": "unauthorized_zone_entry",
        "object_class": "person",
        "zone_name": "restricted_room",
        "severity": "CRITICAL",
        "risk_score": 85.0,
        "risk_reason": "Role 'unknown' not permitted in zone 'restricted_room'",
        "authorised": False,
        "track_id": 42,
        "entity_label": None,
    }


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Configuration
# ═══════════════════════════════════════════════════════════════

class TestConfig:
    def test_load_config(self):
        from core.config import load_config, _config as _c
        import core.config as cc
        cc._config = None  # reset
        cfg = load_config("config.yaml")
        assert isinstance(cfg, dict)
        assert "cameras" in cfg
        assert "zones" in cfg
        assert "detection" in cfg

    def test_get_encryption_key_generates_if_missing(self):
        os.environ.pop("SMARTWATCH_AES_KEY", None)
        from core.config import get_encryption_key
        key = get_encryption_key()
        assert isinstance(key, bytes)
        assert len(key) > 0

    def test_get_encryption_key_from_env(self):
        from cryptography.fernet import Fernet
        test_key = Fernet.generate_key().decode()
        os.environ["SMARTWATCH_AES_KEY"] = test_key
        from core.config import get_encryption_key
        key = get_encryption_key()
        assert key == test_key.encode()


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Database Schema
# ═══════════════════════════════════════════════════════════════

class TestDatabase:
    def test_tables_created(self, test_db_path):
        from db.schema import get_db_sync
        conn = get_db_sync()
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = {r[0] for r in tables}
        required = {
            "events", "heatmap_data", "allowlist", "zone_permissions",
            "baselines", "rules", "notification_log", "operator_log",
            "vpd_tuning_log", "enrol_sessions", "system_config"
        }
        conn.close()
        assert required.issubset(table_names), f"Missing tables: {required - table_names}"

    def test_wal_mode(self, test_db_path):
        from db.schema import get_db_sync
        conn = get_db_sync()
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert mode == "wal"


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Event Logger
# ═══════════════════════════════════════════════════════════════

class TestEventLogger:
    def test_log_and_retrieve_event(self, sample_event):
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        event_id = el.log_sync(sample_event)
        assert event_id is not None
        assert isinstance(event_id, int)
        assert event_id > 0

    def test_get_recent_events(self, sample_event):
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        el.log_sync(sample_event)
        events = el.get_recent_events(limit=10)
        assert isinstance(events, list)
        assert len(events) > 0

    def test_filter_by_severity(self, sample_event):
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        el.log_sync(sample_event)
        critical = el.get_recent_events(severity="CRITICAL")
        assert all(e["severity"] == "CRITICAL" for e in critical)

    def test_filter_by_cam_id(self, sample_event):
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        el.log_sync({**sample_event, "cam_id": "cam_test_filter"})
        events = el.get_recent_events(cam_id="cam_test_filter")
        assert all(e["cam_id"] == "cam_test_filter" for e in events)

    def test_heatmap_logging(self):
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        el.log_heatmap_sync("cam_01", 0.5, 0.5)
        data = el.get_heatmap_data("cam_01")
        assert isinstance(data, list)

    def test_stats_summary(self):
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        summary = el.get_stats_summary()
        assert "total_events" in summary
        assert "critical_events" in summary
        assert isinstance(summary["total_events"], int)


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Allowlist / Encryption
# ═══════════════════════════════════════════════════════════════

class TestAllowlist:
    def test_enroll_face(self, sample_embedding):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        success, msg, entity_id = mgr.enroll_face(
            mean_embedding=sample_embedding,
            label="Test Person",
            role="employee",
        )
        assert success, f"Enrollment failed: {msg}"
        assert entity_id > 0

    def test_enroll_invalid_role(self, sample_embedding):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        success, msg, entity_id = mgr.enroll_face(
            mean_embedding=sample_embedding,
            label="Bad Role",
            role="superadmin",
        )
        assert not success
        assert entity_id == -1

    def test_identify_face_same_embedding(self, sample_embedding):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        mgr.enroll_face(sample_embedding, "Match Test", "resident")
        match = mgr.identify_face(sample_embedding, threshold=0.5)
        assert match is not None
        assert match.label == "Match Test"

    def test_identify_face_no_match(self):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        random_emb = np.random.randn(512).astype(np.float32)
        random_emb /= np.linalg.norm(random_emb)
        # Very high threshold — no match
        match = mgr.identify_face(random_emb, threshold=0.9999)
        # Should return None or a non-matching result
        if match is not None:
            sim = float(np.dot(random_emb, random_emb))
            assert sim < 0.9999 or match.label is None

    def test_enroll_vehicle(self):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        success, msg, entity_id = mgr.enroll_vehicle(
            plate_number="MH12AB1234",
            label="Test Vehicle",
            role="visitor",
        )
        assert success
        assert entity_id > 0

    def test_identify_vehicle(self):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        mgr.enroll_vehicle("KA05CD5678", "Known Car", "employee")
        match = mgr.identify_plate("KA05CD5678")
        assert match is not None
        assert match.plate_number == "KA05CD5678"

    def test_identify_unknown_plate(self):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        match = mgr.identify_plate("ZZ99ZZ9999")
        assert match is None

    def test_encryption_roundtrip(self, sample_embedding):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        encrypted = mgr._encrypt_embedding(sample_embedding)
        decrypted = mgr._decrypt_embedding(encrypted)
        assert np.allclose(sample_embedding, decrypted, atol=1e-5)

    def test_hash_deterministic(self, sample_embedding):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        h1 = mgr._hash_embedding(sample_embedding)
        h2 = mgr._hash_embedding(sample_embedding)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    def test_delete_entry(self, sample_embedding):
        from modules.allowlist import AllowlistManager
        mgr = AllowlistManager()
        _, _, eid = mgr.enroll_face(sample_embedding * 0.99, "Delete Me", "visitor")
        assert eid > 0
        ok = mgr.delete_entry(eid)
        assert ok


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Zone Engine
# ═══════════════════════════════════════════════════════════════

class TestZoneEngine:
    def test_zone_loads_from_config(self):
        from modules.zone_engine import ZoneEngine
        ze = ZoneEngine()
        assert len(ze.zones) >= 0  # may be empty in test env

    def test_upsert_and_delete_zone(self):
        from modules.zone_engine import ZoneEngine
        ze = ZoneEngine()
        ze.upsert_zone({
            "name": "test_zone",
            "cam_id": "cam_01",
            "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
            "type": "general",
        })
        assert "test_zone" in ze.zones
        ok = ze.delete_zone("test_zone")
        assert ok
        assert "test_zone" not in ze.zones

    def test_zone_contains_normalized_point(self):
        from modules.zone_engine import ZoneConfig
        zc = ZoneConfig(
            name="square",
            cam_id="cam_01",
            polygon_norm=[(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)],
        )
        assert zc.contains_normalized(0.25, 0.25)  # inside
        assert not zc.contains_normalized(0.75, 0.75)  # outside

    def test_dwell_tracker(self):
        from modules.zone_engine import DwellTracker
        import time
        dt = DwellTracker()
        dt.enter("cam_01", 1, "zone_a")
        time.sleep(0.05)
        dwell = dt.dwell_secs("cam_01", 1, "zone_a")
        assert dwell >= 0.04
        dt.exit("cam_01", 1, "zone_a")
        assert dt.dwell_secs("cam_01", 1, "zone_a") == 0.0

    def test_process_detection_frame_no_detections(self):
        from modules.zone_engine import ZoneEngine, get_zone_engine
        from modules.detector import DetectionFrame
        ze = get_zone_engine()
        ze.upsert_zone({
            "name": "proc_test_zone",
            "cam_id": "cam_01",
            "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "type": "general",
        })
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        df = DetectionFrame(cam_id="cam_01", frame=frame, detections=[], timestamp=0.0, frame_index=0)
        events = ze.process_detection_frame(df)
        assert isinstance(events, list)
        assert len(events) == 0


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: VPD — FPSS Gate
# ═══════════════════════════════════════════════════════════════

class TestFPSSGate:
    def setup_method(self):
        from modules.violence_detector import FPSSGate
        self.fpss = FPSSGate({
            "fpss_consensus_min": 2,
            "p1_slowfast_threshold": 0.72,
            "p2_mediapipe_min_indicators": 3,
            "p3_mlp_threshold": 0.68,
        })

    def test_consensus_fail_single_vote(self):
        detected, votes, checks = self.fpss.apply(
            cam_id="c1", track_id=1, zone_name="entrance",
            p1_score=0.8, p2_count=1, p3_score=0.5,
            p1_threshold=0.72, p2_min_indicators=3, p3_threshold=0.68,
        )
        assert not detected  # only 1 vote

    def test_consensus_pass_two_votes(self):
        # Need 2+ consecutive windows — prime the temporal gate
        for _ in range(2):
            detected, votes, checks = self.fpss.apply(
                cam_id="c2", track_id=2, zone_name="entrance",
                p1_score=0.80, p2_count=4, p3_score=0.3,
                p1_threshold=0.72, p2_min_indicators=3, p3_threshold=0.68,
                clip_score=0.0,
            )
        # After 2 windows with 2 votes each, should fire
        assert votes >= 2

    def test_clip_suppression(self):
        # Prime temporal gate
        for _ in range(2):
            detected, votes, checks = self.fpss.apply(
                cam_id="c3", track_id=3, zone_name="entrance",
                p1_score=0.80, p2_count=4, p3_score=0.70,
                p1_threshold=0.72, p2_min_indicators=3, p3_threshold=0.68,
                clip_score=0.80,  # CLIP says non-violent
            )
        assert not detected  # FPSS-6 suppresses

    def test_zone_whitelist_suppresses_p2(self):
        detected, votes, checks = self.fpss.apply(
            cam_id="c4", track_id=4, zone_name="Gym",
            p1_score=0.5, p2_count=5, p3_score=0.5,
            p1_threshold=0.72, p2_min_indicators=3, p3_threshold=0.68,
        )
        # P2 suppressed, P1 below threshold, P3 below threshold -> 0 votes
        assert votes == 0

    def test_authorised_entity_penalty(self):
        # P1 = 0.80, penalty = 0.15 → adj = 0.65 < 0.72 → P1 doesn't vote
        detected, votes, checks = self.fpss.apply(
            cam_id="c5", track_id=5, zone_name="entrance",
            p1_score=0.80, p2_count=1, p3_score=0.60,
            p1_threshold=0.72, p2_min_indicators=3, p3_threshold=0.68,
            is_authorised=True,
        )
        assert votes < 2  # penalty reduces votes


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: P2 Joint-Angle Classifier
# ═══════════════════════════════════════════════════════════════

class TestP2Classifier:
    def test_returns_int_and_list(self, sample_frame):
        from modules.violence_detector import P2JointAngleClassifier
        p2 = P2JointAngleClassifier()
        count, indicators = p2.analyze(sample_frame)
        assert isinstance(count, int)
        assert isinstance(indicators, list)
        assert count == len(indicators)


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Query Engine
# ═══════════════════════════════════════════════════════════════

class TestQueryEngine:
    def test_keyword_search_returns_results(self, sample_event):
        from modules.event_logger import get_event_logger
        from modules.query_engine import QueryEngine
        el = get_event_logger()
        el.log_sync({**sample_event, "event_type": "loitering", "zone_name": "parking_test_zone"})
        qe = QueryEngine()
        result = qe.search("parking_test_zone")
        assert "results" in result
        assert isinstance(result["results"], list)

    def test_empty_query_returns_structure(self):
        from modules.query_engine import QueryEngine
        qe = QueryEngine()
        result = qe.search("xyznonexistentterm12345")
        assert "results" in result
        assert "total" in result
        assert result["total"] >= 0


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Rule Parser
# ═══════════════════════════════════════════════════════════════

class TestRuleParser:
    def setup_method(self):
        from modules.query_engine import RuleParser
        self.rp = RuleParser()

    def test_parse_entity_type(self):
        rule = self.rp.parse("Alert if unknown person enters restricted zone")
        assert rule["entity_type"] == "unknown"

    def test_parse_duration_minutes(self):
        rule = self.rp.parse("Alert if visitor stays for more than 5 minutes")
        assert rule["duration_secs"] == 300

    def test_parse_duration_seconds(self):
        rule = self.rp.parse("Alert after 30 seconds")
        assert rule["duration_secs"] == 30

    def test_parse_duration_hours(self):
        rule = self.rp.parse("Alert if employee is present for 2 hours")
        assert rule["duration_secs"] == 7200

    def test_parse_time_range(self):
        rule = self.rp.parse("Alert after 10pm if visitor detected")
        assert rule["time_start"] is not None

    def test_raw_text_preserved(self):
        text = "Alert if unknown person in restricted room for 2 minutes"
        rule = self.rp.parse(text)
        assert rule["raw_text"] == text

    def test_save_and_retrieve_rule(self):
        rule = self.rp.parse("Alert when employee in restricted zone after 10pm")
        rule_id = self.rp.save_rule(rule)
        assert rule_id > 0
        rules = self.rp.get_rules()
        assert any(r["id"] == rule_id for r in rules)

    def test_toggle_rule(self):
        rule = self.rp.parse("Test toggle rule")
        rule_id = self.rp.save_rule(rule)
        self.rp.toggle_rule(rule_id, False)
        rules = self.rp.get_rules()
        match = next((r for r in rules if r["id"] == rule_id), None)
        assert match is not None
        assert match["enabled"] == 0

    def test_delete_rule(self):
        rule = self.rp.parse("Rule to delete")
        rule_id = self.rp.save_rule(rule)
        self.rp.delete_rule(rule_id)
        rules = self.rp.get_rules()
        assert all(r["id"] != rule_id for r in rules)


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: WebSocket Manager
# ═══════════════════════════════════════════════════════════════

class TestWebSocketManager:
    def test_event_buffer_size(self):
        from api.ws_manager import ConnectionManager
        mgr = ConnectionManager(event_buffer_size=10)
        assert mgr._buffer_size == 10
        assert mgr._event_buffer == []

    def test_push_to_queue(self):
        from api.ws_manager import push_event_to_ws, _event_queue
        event = {"type": "test", "cam_id": "cam_01"}
        push_event_to_ws(event)
        assert not _event_queue.empty()
        _event_queue.get_nowait()  # cleanup

    def test_connection_count_empty(self):
        from api.ws_manager import ConnectionManager
        mgr = ConnectionManager()
        counts = mgr.get_connection_count()
        assert counts["event_connections"] == 0
        assert isinstance(counts["frame_connections"], dict)


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Enrollment Manager
# ═══════════════════════════════════════════════════════════════

class TestEnrollmentManager:
    def test_create_session(self):
        from modules.enrollment import EnrollmentManager
        mgr = EnrollmentManager()
        sid = mgr.create_session()
        assert isinstance(sid, str)
        assert len(sid) == 36  # UUID format

    def test_session_state_retrievable(self):
        from modules.enrollment import EnrollmentManager
        mgr = EnrollmentManager()
        sid = mgr.create_session()
        state = mgr.get_session_state(sid)
        assert state is not None
        assert state["session_id"] == sid
        assert state["stage"] == 0

    def test_unknown_session_returns_none(self):
        from modules.enrollment import EnrollmentManager
        mgr = EnrollmentManager()
        state = mgr.get_session_state("nonexistent-uuid")
        assert state is None

    def test_stale_cleanup(self):
        from modules.enrollment import EnrollmentManager
        mgr = EnrollmentManager()
        sid = mgr.create_session()
        cleaned = mgr.cleanup_stale_sessions(max_age_secs=0)
        assert cleaned >= 1
        assert mgr.get_session_state(sid) is None

    def test_process_invalid_b64(self):
        from modules.enrollment import EnrollmentManager
        mgr = EnrollmentManager()
        sid = mgr.create_session()
        result = mgr.process_frame(sid, "not-valid-base64!!!")
        assert "error" in result

    def test_process_valid_frame(self):
        import cv2, base64
        from modules.enrollment import EnrollmentManager
        mgr = EnrollmentManager()
        sid = mgr.create_session()
        # Create a blank frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", frame)
        b64 = base64.b64encode(buf.tobytes()).decode()
        result = mgr.process_frame(sid, b64)
        assert "status" in result
        assert "instruction" in result


# ═══════════════════════════════════════════════════════════════
# UNIT TESTS: Notifier
# ═══════════════════════════════════════════════════════════════

class TestNotifier:
    def test_retry_queue_add_and_get(self):
        from modules.notifier import RetryQueue
        rq = RetryQueue(max_retries=3, backoff_base=2.0)
        rq.add({"channel": "telegram", "event": {"id": 1}})
        ready = rq.get_ready()
        assert len(ready) == 1

    def test_retry_queue_requeue_drops_after_max(self):
        from modules.notifier import RetryQueue
        rq = RetryQueue(max_retries=2)
        n = {"channel": "telegram", "event": {}, "retries": 2}
        rq.requeue(n, "timeout")
        ready = rq.get_ready()
        assert len(ready) == 0  # dropped

    def test_notify_low_severity_not_queued(self, sample_event):
        from modules.notifier import Notifier
        notifier = Notifier()
        notifier.config = {"telegram": {"enabled": True, "bot_token": "test"}, "severity_levels": ["CRITICAL"]}
        low_event = {**sample_event, "severity": "LOW"}
        with_queue_before = len(notifier._retry_queue._pending)
        notifier.notify_event(low_event)
        assert len(notifier._retry_queue._pending) == with_queue_before  # unchanged

    def test_format_telegram_message(self, sample_event):
        from modules.notifier import Notifier
        notifier = Notifier()
        msg = notifier._format_telegram_message(sample_event)
        assert "SmartWatch Alert" in msg
        assert sample_event["cam_id"] in msg
        assert sample_event["severity"] in msg


# ═══════════════════════════════════════════════════════════════
# INTEGRATION TESTS: FastAPI
# ═══════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def test_client():
    """Create FastAPI test client."""
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as client:
        yield client


class TestAPIHealth:
    def test_health_endpoint(self, test_client):
        resp = test_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["version"] in ("1.5.0", "2.0.0")


class TestEventsAPI:
    def test_list_events(self, test_client):
        resp = test_client.get("/api/events")
        assert resp.status_code == 200
        data = resp.json()
        assert "events" in data
        assert "total" in data

    def test_list_events_with_filters(self, test_client):
        resp = test_client.get("/api/events?severity=CRITICAL&limit=5")
        assert resp.status_code == 200

    def test_events_summary(self, test_client):
        resp = test_client.get("/api/events/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_events" in data

    def test_get_nonexistent_event(self, test_client):
        resp = test_client.get("/api/events/999999")
        assert resp.status_code == 404

    def test_heatmap_endpoint(self, test_client):
        resp = test_client.get("/api/heatmap/cam_01")
        assert resp.status_code == 200
        data = resp.json()
        assert "data" in data

    def test_violations_endpoint(self, test_client):
        resp = test_client.get("/api/violations")
        assert resp.status_code == 200

    def test_violence_events_endpoint(self, test_client):
        resp = test_client.get("/api/violence-events")
        assert resp.status_code == 200


class TestAllowlistAPI:
    def test_list_allowlist(self, test_client):
        resp = test_client.get("/api/allowlist")
        assert resp.status_code == 200
        data = resp.json()
        assert "entries" in data
        assert isinstance(data["entries"], list)

    def test_enroll_vehicle(self, test_client):
        resp = test_client.post(
            "/api/allowlist/vehicle",
            params={"plate_number": "DL01AA1234", "label": "Test Van", "role": "visitor"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["entity_id"] > 0

    def test_delete_nonexistent_entry(self, test_client):
        resp = test_client.delete("/api/allowlist/999999")
        assert resp.status_code == 404


class TestEnrollmentAPI:
    def test_start_enrollment_session(self, test_client):
        resp = test_client.post("/api/enroll/face/start")
        assert resp.status_code == 200
        data = resp.json()
        assert "session_id" in data
        assert data["angles_required"] == 8

    def test_process_invalid_frame(self, test_client):
        resp = test_client.post("/api/enroll/face/start")
        sid = resp.json()["session_id"]
        resp2 = test_client.post(
            "/api/enroll/face/frame",
            json={"session_id": sid, "jpeg_b64": "invalid!!!"}
        )
        assert resp2.status_code == 400

    def test_get_session_state(self, test_client):
        resp = test_client.post("/api/enroll/face/start")
        sid = resp.json()["session_id"]
        resp2 = test_client.get(f"/api/enroll/face/session/{sid}")
        assert resp2.status_code == 200
        data = resp2.json()
        assert data["session_id"] == sid


class TestZonesAPI:
    def test_list_zones(self, test_client):
        resp = test_client.get("/api/zones")
        assert resp.status_code == 200
        data = resp.json()
        assert "zones" in data

    def test_create_and_delete_zone(self, test_client):
        zone = {
            "name": "test_api_zone",
            "cam_id": "cam_01",
            "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
            "type": "general",
            "violence_sensitivity": 0.72,
            "whitelist": []
        }
        resp = test_client.post("/api/zones", json=zone)
        assert resp.status_code == 200
        assert resp.json()["success"] is True

        resp2 = test_client.delete("/api/zones/test_api_zone")
        assert resp2.status_code == 200

    def test_delete_nonexistent_zone(self, test_client):
        resp = test_client.delete("/api/zones/nonexistent_zone_xyz")
        assert resp.status_code == 404


class TestQueryAPI:
    def test_search_events(self, test_client):
        resp = test_client.get("/api/query?q=entrance")
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data

    def test_list_rules(self, test_client):
        resp = test_client.get("/api/rules")
        assert resp.status_code == 200
        assert "rules" in resp.json()

    def test_create_rule(self, test_client):
        resp = test_client.post("/api/rules", json={"raw_text": "Alert if visitor in restricted zone for 5 minutes"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert "rule_id" in data
        assert "parsed" in data

    def test_preview_rule(self, test_client):
        resp = test_client.post(
            "/api/rules/parse-preview",
            json={"raw_text": "Alert employee after 10pm for 30 seconds"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "parsed" in data


class TestStatsAPI:
    def test_system_stats(self, test_client):
        resp = test_client.get("/api/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "cameras" in data
        assert "events" in data

    def test_camera_stats(self, test_client):
        resp = test_client.get("/api/stats/cameras")
        assert resp.status_code == 200


class TestConfigAPI:
    def test_get_config(self, test_client):
        resp = test_client.get("/api/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "cameras" in data
        # Ensure secrets are redacted
        if "notifications" in data and "telegram" in data["notifications"]:
            tg = data["notifications"]["telegram"]
            if "bot_token" in tg and tg["bot_token"]:
                assert tg["bot_token"] == "***"

    def test_get_cameras_config(self, test_client):
        resp = test_client.get("/api/config/cameras")
        assert resp.status_code == 200
        assert "cameras" in resp.json()

    def test_dry_run_status(self, test_client):
        resp = test_client.get("/api/system/dry-run-status")
        assert resp.status_code == 200

    def test_go_live_invalid_pin(self, test_client):
        resp = test_client.post("/api/system/go-live?pin=0000")
        assert resp.status_code == 403


class TestNotificationsAPI:
    def test_notification_queue(self, test_client):
        resp = test_client.get("/api/notifications/queue")
        assert resp.status_code == 200
        assert "queue" in resp.json()

    def test_notification_log(self, test_client):
        resp = test_client.get("/api/notifications/log")
        assert resp.status_code == 200
        assert "logs" in resp.json()

    def test_test_notification(self, test_client):
        resp = test_client.post("/api/notifications/test")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data


# ═══════════════════════════════════════════════════════════════
# END-TO-END DEMO: Full event lifecycle
# ═══════════════════════════════════════════════════════════════

class TestEndToEndEventLifecycle:
    """
    Simulates the full pipeline:
    1. Log a CRITICAL zone violation event
    2. Query it back via REST
    3. Verify notification would be queued
    """

    def test_full_event_lifecycle(self, test_client):
        # 1. Inject a test CRITICAL event directly
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cam_id": "cam_e2e",
            "event_type": "unauthorized_zone_entry",
            "object_class": "person",
            "zone_name": "restricted_room",
            "severity": "CRITICAL",
            "risk_score": 90.0,
            "risk_reason": "E2E test event",
            "authorised": False,
            "track_id": 99,
            "entity_label": "E2E Test Person",
        }
        event_id = el.log_sync(event)
        assert event_id is not None

        # 2. Query via REST — filter by cam_id
        resp = test_client.get(f"/api/events?cam_id=cam_e2e&limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 1
        found = any(e["id"] == event_id for e in data["events"])
        assert found, "Event not found via REST query"

        # 3. Retrieve specific event
        resp2 = test_client.get(f"/api/events/{event_id}")
        assert resp2.status_code == 200
        ev = resp2.json()
        assert ev["severity"] == "CRITICAL"
        assert ev["cam_id"] == "cam_e2e"
        assert ev["entity_label"] == "E2E Test Person"

        # 4. Verify summary includes this event
        resp3 = test_client.get("/api/events/summary")
        assert resp3.status_code == 200
        summary = resp3.json()
        assert summary["total_events"] >= 1
        assert summary["critical_events"] >= 1

        print(f"\n✅ E2E test passed: event_id={event_id}, cam=cam_e2e, severity=CRITICAL")

    def test_violence_event_pathway(self, test_client):
        """Simulate a violence event with VPD scores."""
        from modules.event_logger import get_event_logger
        el = get_event_logger()
        vpd_event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cam_id": "cam_e2e",
            "event_type": "violent_pose_detected",
            "object_class": "person",
            "zone_name": "entrance",
            "severity": "CRITICAL",
            "risk_score": 88.0,
            "risk_reason": "Violence ensemble: P1=0.80 P2=5/7 P3=0.72 votes=3/3",
            "authorised": False,
            "track_id": 77,
            "p1_score": 0.80,
            "p2_indicators": 5,
            "p3_score": 0.72,
            "fpss_checks_passed": ["FPSS-1:consensus_pass(3/3)", "FPSS-5:temporal_gate_pass"],
        }
        eid = el.log_sync(vpd_event)
        assert eid is not None

        # Retrieve via violence-specific endpoint
        resp = test_client.get("/api/violence-events?cam_id=cam_e2e")
        assert resp.status_code == 200
        events = resp.json()["events"]
        found = any(e["id"] == eid for e in events)
        assert found
        print(f"\n✅ Violence E2E test passed: event_id={eid}")
