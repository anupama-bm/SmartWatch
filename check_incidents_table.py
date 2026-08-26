import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")
from modules.database import Database
import time

db = Database(db_path="smartwatch.db")
with db._connect() as conn:
    rows = conn.execute("SELECT * FROM incidents ORDER BY timestamp DESC LIMIT 10").fetchall()

print("Total incidents found (last 10):", len(rows))
now = time.time()
for r in rows:
    row = dict(r)
    age_hours = (now - row["timestamp"]) / 3600
    print("  id=" + str(row["incident_id"]) + " cam=" + str(row["camera_id"]) +
          " pred=" + str(row["prediction"]) + " conf=" + str(round(row["confidence_score"], 3)) +
          " sev=" + str(row["severity"]) + " ts=" + str(row["timestamp"]) +
          " (~" + str(round(age_hours, 1)) + "h ago)")

with db._connect() as conn:
    count = conn.execute("SELECT COUNT(*) as c FROM incidents").fetchone()
print("Total incidents in table overall:", dict(count)["c"])
