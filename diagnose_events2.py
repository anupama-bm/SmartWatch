import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

from db.schema import get_db_sync

conn = get_db_sync()

print("=== All tables in the database ===")
tables = conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()
print([dict(r) for r in tables])

# Try the most likely table name for events/alerts
for table_name in ["events", "alerts", "event_log"]:
    try:
        print(f"\n=== Trying table: {table_name} ===")
        cols = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        if not cols:
            print(f"(table '{table_name}' does not exist)")
            continue
        print("Columns:", [dict(c)["name"] for c in cols])

        rows = conn.execute(
            f"SELECT * FROM {table_name} WHERE cam_id = ? ORDER BY id DESC LIMIT 10",
            ("cam_dfcc25d3",),
        ).fetchall()
        print(f"Rows for cam_dfcc25d3 ({len(rows)} found):")
        for r in rows:
            print(dict(r))
    except Exception as e:
        print(f"Error querying '{table_name}': {e}")

conn.close()
print("\n=== Script finished ===")
