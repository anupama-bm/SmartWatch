import sys
sys.path.insert(0, r'C:\Users\lenovo\Desktop\SmartWatch')
from db.schema import get_db_sync
import json

conn = get_db_sync()

print("=== P1 vs P3 status for every final_verdict event ===")
rows = conn.execute(
    "SELECT * FROM events WHERE event_type = 'final_verdict' ORDER BY id DESC LIMIT 20"
).fetchall()

if not rows:
    print("(no final_verdict events found)")

for r in rows:
    row = dict(r)
    meta = json.loads(row.get('metadata') or '{}')
    print(f"job_id={meta.get('job_id')}  cam={row.get('cam_id')}")
    print(f"   P1 voted={meta.get('p1_voted')}  P1 max_score={meta.get('p1_max_score')}")
    print(f"   P3 voted={meta.get('p3_voted')}  P3 score={meta.get('p3_score')}")
    print(f"   verdict={row.get('object_class')}  votes={meta.get('votes')}/{meta.get('available_pathways')}")
    print()

print("=== Script finished ===")