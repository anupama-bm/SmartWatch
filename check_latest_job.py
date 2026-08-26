import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

from db.schema import get_db_sync

conn = get_db_sync()

print("=== Last 5 analysis_jobs (most recent first) ===")
jobs = conn.execute(
    "SELECT id, video_id, cam_id, status, started_at, finished_at FROM analysis_jobs ORDER BY id DESC LIMIT 5"
).fetchall()
for j in jobs:
    print(dict(j))

print("\n=== Last 5 uploaded_videos (most recent first) ===")
vids = conn.execute(
    "SELECT id, cam_id, file_path, uploaded_at, status FROM uploaded_videos ORDER BY id DESC LIMIT 5"
).fetchall()
for v in vids:
    print(dict(v))

print("\n=== Last 3 final_verdict events with full metadata ===")
verdicts = conn.execute(
    "SELECT * FROM events WHERE event_type = 'final_verdict' ORDER BY id DESC LIMIT 3"
).fetchall()
for v in verdicts:
    print(dict(v))