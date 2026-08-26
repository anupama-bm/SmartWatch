import sys
sys.path.insert(0, r'C:\Users\lenovo\Desktop\SmartWatch')
from db.schema import get_db_sync

conn = get_db_sync()

print("=== final_verdict events (most recent 5) ===")
rows = conn.execute(
    "SELECT * FROM events WHERE event_type = 'final_verdict' ORDER BY id DESC LIMIT 5"
).fetchall()
if not rows:
    print("(none found)")
for r in rows:
    print(dict(r))

print()
print("=== All event_types currently in the table (distinct) ===")
rows2 = conn.execute(
    "SELECT DISTINCT event_type FROM events"
).fetchall()
for r in rows2:
    print(dict(r))

print()
print("=== Script finished ===")