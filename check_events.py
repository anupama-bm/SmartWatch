import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

from db.schema import get_db_sync

conn = get_db_sync()
rows = conn.execute(
    "SELECT event_type, object_class, risk_score, timestamp FROM events ORDER BY id DESC LIMIT 10"
).fetchall()

for r in rows:
    print(dict(r))
