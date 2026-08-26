# test_full_job.py
import sys
sys.path.insert(0, ".")

from db.schema import get_db_sync
from modules.analysis_engine import get_analysis_pipeline

row = dict(get_db_sync().execute("SELECT * FROM uploaded_videos WHERE id = 20").fetchone())
print("Video row:", row)

pipeline = get_analysis_pipeline()  # uses the real singleton, matches production
job_id = pipeline.submit_video(video_id=20, cam_id=row["cam_id"], file_path=row["file_path"])
print("Submitted job_id:", job_id)

import time
while True:
    status = pipeline.get_job_status(job_id)
    print("Status:", status["status"], "| frames_analyzed:", status.get("frames_analyzed"))
    if status["status"] in ("done", "error"):
        break
    time.sleep(2)

print("Final job record:", status)