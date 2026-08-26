"""
SmartWatch Database Schema & Initialization
SQLite with aiosqlite for async operations
"""

import aiosqlite
import asyncio
import os
from pathlib import Path
from loguru import logger


DB_PATH = os.getenv("DB_PATH", "data/smartwatch.db")


CREATE_TABLES_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    cam_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    object_class TEXT,
    zone_name TEXT,
    severity TEXT NOT NULL DEFAULT 'LOW',
    risk_score REAL DEFAULT 0,
    risk_reason TEXT,
    authorised INTEGER DEFAULT 0,
    frame_index INTEGER,
    clip_url TEXT,
    track_id INTEGER,
    entity_label TEXT,
    p1_score REAL,
    p2_indicators INTEGER,
    p3_score REAL,
    fpss_checks_passed TEXT,
    metadata TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_cam_id ON events(cam_id);
CREATE INDEX IF NOT EXISTS idx_events_event_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_severity ON events(severity);

CREATE TABLE IF NOT EXISTS heatmap_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cam_id TEXT NOT NULL,
    hour_bin INTEGER NOT NULL,
    x_cell INTEGER NOT NULL,
    y_cell INTEGER NOT NULL,
    count INTEGER DEFAULT 1,
    UNIQUE(cam_id, hour_bin, x_cell, y_cell)
);

CREATE TABLE IF NOT EXISTS loitering_heatmap (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cam_id TEXT NOT NULL,
    hour_bin INTEGER NOT NULL,
    x_cell INTEGER NOT NULL,
    y_cell INTEGER NOT NULL,
    count INTEGER DEFAULT 1,
    UNIQUE(cam_id, hour_bin, x_cell, y_cell)
);

CREATE TABLE IF NOT EXISTS allowlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    embedding_hash TEXT NOT NULL UNIQUE,
    encrypted_embedding BLOB NOT NULL,
    label TEXT,
    role TEXT NOT NULL DEFAULT 'visitor',
    enrolled_at TEXT NOT NULL,
    gait_signature TEXT,
    head_shape TEXT,
    plate_number TEXT,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_allowlist_role ON allowlist(role);
CREATE INDEX IF NOT EXISTS idx_allowlist_hash ON allowlist(embedding_hash);

CREATE TABLE IF NOT EXISTS zone_permissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id INTEGER NOT NULL REFERENCES allowlist(id) ON DELETE CASCADE,
    entity_type TEXT NOT NULL,
    zone_name TEXT NOT NULL,
    permitted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(entity_id, zone_name)
);

CREATE TABLE IF NOT EXISTS zone_graph (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cam_a TEXT NOT NULL,
    cam_b TEXT NOT NULL,
    distance_m REAL,
    min_travel_s REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS baselines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    zone_name TEXT NOT NULL,
    hour_bin INTEGER NOT NULL,
    mean_dwell REAL DEFAULT 0,
    std_dwell REAL DEFAULT 0,
    mean_count REAL DEFAULT 0,
    std_count REAL DEFAULT 0,
    sample_size INTEGER DEFAULT 0,
    template_type TEXT,
    last_updated TEXT,
    UNIQUE(zone_name, hour_bin)
);

CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_text TEXT NOT NULL,
    entity_type TEXT,
    zone_name TEXT,
    time_start TEXT,
    time_end TEXT,
    threshold REAL,
    duration_secs INTEGER,
    enabled INTEGER DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notification_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER REFERENCES events(id),
    channel TEXT NOT NULL,
    delivered_at TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    retry_count INTEGER DEFAULT 0,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS upload_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER REFERENCES events(id),
    local_path TEXT NOT NULL,
    bucket TEXT NOT NULL,
    key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    retries INTEGER DEFAULT 0,
    last_attempt TEXT
);

CREATE TABLE IF NOT EXISTS operator_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type TEXT NOT NULL,
    detail TEXT,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vpd_tuning_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cam_id TEXT NOT NULL,
    zone_name TEXT,
    pathway TEXT NOT NULL,
    threshold_used REAL,
    fpss_checks TEXT,
    vote_result INTEGER,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS enrol_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL UNIQUE,
    stage INTEGER DEFAULT 0,
    angle_captured TEXT DEFAULT '[]',
    liveness_pass INTEGER DEFAULT 0,
    quality_score REAL DEFAULT 0,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS dry_run_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER REFERENCES events(id),
    would_have_fired INTEGER DEFAULT 1,
    pathway_breakdown TEXT,
    operator_reviewed INTEGER DEFAULT 0,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

INSERT OR IGNORE INTO system_config VALUES ('dry_run_active', 'false', datetime('now'));
INSERT OR IGNORE INTO system_config VALUES ('live_mode', 'false', datetime('now'));
INSERT OR IGNORE INTO system_config VALUES ('dry_run_completed', 'false', datetime('now'));
"""


async def init_db(db_path: str = DB_PATH) -> None:
    """Initialize the SQLite database with all tables."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(db_path) as db:
        await db.executescript(CREATE_TABLES_SQL)
        await db.commit()
    logger.info(f"Database initialized at {db_path}")


async def get_db():
    """Async context manager for database connections."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        yield db


def get_db_sync():
    """Synchronous DB connection for background threads."""
    import sqlite3
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


if __name__ == "__main__":
    asyncio.run(init_db())
    print("Database initialized successfully.")
