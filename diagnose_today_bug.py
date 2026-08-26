import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

import time
from datetime import datetime, timezone
from modules.database import Database

db = Database(db_path="smartwatch.db")

print("=== Current server time ===")
now = time.time()
print("Epoch:", now)
print("UTC:  ", datetime.fromtimestamp(now, tz=timezone.utc))
print("Local:", datetime.fromtimestamp(now))

print("\n=== ALL incidents in DB (most recent first) ===")
with db._connect() as conn:
    rows = conn.execute("SELECT * FROM incidents ORDER BY timestamp DESC").fetchall()

for r in rows:
    row = dict(r)
    ts = row["timestamp"]
    age_hours = (now - ts) / 3600
    print(f"  id={row['incident_id']} ts={ts} "
          f"UTC={datetime.fromtimestamp(ts, tz=timezone.utc)} "
          f"local={datetime.fromtimestamp(ts)} (~{age_hours:.1f}h ago)")

print("\n=== What the NLP pipeline generates for 'today' ===")
from modules.nlp.query_to_json import QueryToJSONConverter
from modules.nlp.sql_generator import SQLGenerator, CameraResolver

converter = QueryToJSONConverter()
generator = SQLGenerator(camera_resolver=CameraResolver(database=db))

query_json = converter.convert("Show all incidents today")
print("query_json:", query_json)

generated = generator.generate(query_json)
print("Generated SQL:", generated.sql)
print("Generated params:", generated.params)

