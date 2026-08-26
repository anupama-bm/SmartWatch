"""
SmartWatch DB Migration v2
Adds: cameras, uploaded_videos, users, login_attempts, analysis_results
Run: python db/migrate_v2.py
"""
import sqlite3, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

DB_PATH = os.getenv("DB_PATH", "data/smartwatch.db")

MIGRATION_SQL = """
-- ─── Feature 1: Camera Management ─────────────────────────────────────
CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'upload',  -- 'upload' | 'rtsp' | 'webcam'
    source_uri TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS uploaded_videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cam_id TEXT NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    original_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    duration_secs REAL,
    format TEXT,
    width INTEGER,
    height INTEGER,
    fps REAL,
    uploaded_at TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'ready'  -- 'ready' | 'processing' | 'analyzed' | 'error'
);

CREATE INDEX IF NOT EXISTS idx_videos_cam_id ON uploaded_videos(cam_id);

-- ─── Feature 2: Video Analysis Engine ─────────────────────────────────
CREATE TABLE IF NOT EXISTS analysis_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES uploaded_videos(id) ON DELETE CASCADE,
    cam_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',  -- 'queued'|'running'|'done'|'error'
    started_at TEXT,
    finished_at TEXT,
    frames_analyzed INTEGER DEFAULT 0,
    detections_found INTEGER DEFAULT 0,
    alerts_generated INTEGER DEFAULT 0,
    error_msg TEXT
);

CREATE TABLE IF NOT EXISTS analysis_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES analysis_jobs(id) ON DELETE CASCADE,
    cam_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp_secs REAL NOT NULL,
    detection_type TEXT NOT NULL,  -- 'motion'|'person'|'suspicious'|'violence'
    confidence REAL NOT NULL,
    bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
    metadata TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_analysis_job_id ON analysis_results(job_id);
CREATE INDEX IF NOT EXISTS idx_analysis_cam_id ON analysis_results(cam_id);

-- ─── Feature 3: Alerts (extended) ─────────────────────────────────────
-- events table already exists; add analysis source column
ALTER TABLE events ADD COLUMN analysis_job_id INTEGER REFERENCES analysis_jobs(id);
-- (ignore error if column already exists)

-- ─── Feature 4: PIN Authentication ────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    pin_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_login TEXT,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS login_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    ip_address TEXT,
    success INTEGER NOT NULL DEFAULT 0,
    attempted_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_login_username ON login_attempts(username);
CREATE INDEX IF NOT EXISTS idx_login_time ON login_attempts(attempted_at);

-- ─── Auth sessions ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS auth_sessions (
    token TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at TEXT NOT NULL,
    ip_address TEXT
);
"""

def run_migration():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True) if os.path.dirname(DB_PATH) else None
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    for stmt in MIGRATION_SQL.split(';'):
        stmt = stmt.strip()
        if not stmt:
            continue
        try:
            conn.execute(stmt)
        except sqlite3.OperationalError as e:
            # Ignore "duplicate column" from ALTER TABLE
            if "duplicate column" in str(e).lower():
                pass
            else:
                print(f"Warning: {e}")

    conn.commit()
    conn.close()
    print(f"Migration v2 complete: {DB_PATH}")

if __name__ == "__main__":
    run_migration()
