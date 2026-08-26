from modules.database import Database

DB_PATH = "smartwatch.db"


def main():
    db = Database(db_path=DB_PATH)
    cameras = db.list_cameras()

    if not cameras:
        print("No cameras found in the database. Nothing to do.")
        return

    cameras_sorted = sorted(cameras, key=lambda c: c["camera_id"])

    renamed = []
    skipped = []

    for i, cam in enumerate(cameras_sorted, start=1):
        friendly_name = f"CAM-{i:02d}"

        if cam["camera_name"] != cam["camera_id"]:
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

    print("\nDone.")


if __name__ == "__main__":
    main()
