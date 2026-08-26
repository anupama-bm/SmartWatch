"""
assign_camera_names.py

One-time migration script: assigns friendly display names (CAM-01, CAM-02,
...) to your existing cameras, so natural-language queries like "Camera
CAM-03" can actually resolve to a real camera_id via sql_generator.py's
CameraResolver.

Run this ONCE from your project root:
    python assign_camera_names.py

Safe to re-run: cameras that already have a non-hex-matching camera_name
(i.e. someone already renamed them) are left untouched. Only cameras
where camera_name == camera_id (the default/unset state) get assigned a
new CAM-XX name.

After running, verify with:
    python -c "from modules.database import Database; db = Database('smartwatch.db'); print(db.list_cameras())"
"""

from modules.database import Database

DB_PATH = "smartwatch.db"


def main():
    db = Database(db_path=DB_PATH)
    cameras = db.list_cameras()

    if not cameras:
        print("No cameras found in the database. Nothing to do.")
        return

    # Sort by camera_id for a stable, repeatable assignment order.
    cameras_sorted = sorted(cameras, key=lambda c: c["camera_id"])

    renamed = []
    skipped = []

    for i, cam in enumerate(cameras_sorted, start=1):
        friendly_name = f"CAM-{i:02d}"

        if cam["camera_name"] != cam["camera_id"]:
            # Already has a custom name - don't overwrite it.
            skipped.append((cam["camera_id"], cam["camera_name"]))
            continue

        db.register_camera(
            camera_id=cam["camera_id"],
            camera_name=friendly_name,
            camera_status=cam["camera_status"],
            camera_type=cam["camera_type"],
        )
        renamed.append((cam["camera_id"], friendly_name))

    print(f"Renamed {len(renamed)} camera(s):")
    for camera_id, name in renamed:
        print(f"  {camera_id}  ->  {name}")

    if skipped:
        print(f"\nSkipped {len(skipped)} camera(s) that already had a custom name:")
        for camera_id, name in skipped:
            print(f"  {camera_id}  (kept as '{name}')")

    print("\nDone. Verify with:")
    print("  python -c \"from modules.database import Database; "
          "db = Database('smartwatch.db'); print(db.list_cameras())\"")


if __name__ == "__main__":
    main()