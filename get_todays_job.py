import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

from db.schema import get_db_sync

conn = get_db_sync()
job = conn.execute("SELECT * FROM analysis_jobs ORDER BY id DESC LIMIT 1").fetchone()
job = dict(job)
print("Latest job:", job)

video = conn.execute("SELECT * FROM uploaded_videos WHERE id = ?", (job["video_id"],)).fetchone()
print("Video file:", dict(video))

