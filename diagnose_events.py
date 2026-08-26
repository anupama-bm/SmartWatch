import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

from db.schema import get_db_sync

conn = get_db_sync()

print("=== Distinct detection types for cam_dfcc25d3 ===")
rows = conn.execute(
    "SELECT DISTINCT detection_type FROM analysis_results WHERE cam_id = ?",
    ("cam_dfcc25d3",),
).fetchall()
print([dict(r) for r in rows])

print("=== Total row count for cam_dfcc25d3 ===")
count = conn.execute(
    "SELECT COUNT(*) as c FROM analysis_results WHERE cam_id = ?",
    ("cam_dfcc25d3",),
).fetchone()
print(dict(count))

print("=== All distinct cam_ids in the table (in case name doesn't match) ===")
all_cams = conn.execute(
    "SELECT DISTINCT cam_id FROM analysis_results"
).fetchall()
print([dict(r) for r in all_cams])

conn.close()
print("=== Script finished ===")