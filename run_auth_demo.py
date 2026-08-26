#!/usr/bin/env python3
"""
Demo of SmartWatch authentication:

* initialise the DB (creates tables if missing)
* create a new user – the generated PIN is printed
* log the same user in with that PIN
"""

import os
import asyncio
from typing import Tuple

# ----------------------------------------------------------------------
# 1️⃣  Point the app to the SQLite DB used by the rest of the project
# ----------------------------------------------------------------------
os.environ["DB_PATH"] = "data/smartwatch.db"          # <‑‑ relative to project root

# ----------------------------------------------------------------------
# 2️⃣  Import the async DB‑initialiser and the AuthManager factory
# ----------------------------------------------------------------------
from db.schema import init_db          # async initialiser
from modules.auth import get_auth_manager

# ----------------------------------------------------------------------
# 3️⃣  Helper that prints a nice header for each step
# ----------------------------------------------------------------------
def _h(msg: str) -> None:
    print("\n=== " + msg + " ===\n")

# ----------------------------------------------------------------------
# 4️⃣  Main coroutine – everything runs sequentially
# ----------------------------------------------------------------------
async def main() -> None:
    # --------------------------------------------------------------
    #   Initialise the DB (creates tables if they don't exist)
    # --------------------------------------------------------------
    _h("Initialising the DB")
    await init_db()                     # safe to call repeatedly

    # --------------------------------------------------------------
    #   Get the singleton AuthManager
    # --------------------------------------------------------------
    am = get_auth_manager()

    # --------------------------------------------------------------
    #   1️⃣ Create a brand‑new user
    # --------------------------------------------------------------
    _h("Creating user 'anu'")
    ok, msg, pin = am.create_user("anu95")
    print(f"create_user → ok={ok}, msg={msg}, PIN={pin}")

    if not ok:
        # If the username already existed, stop – you can't log‑in with a
        # PIN that wasn't generated.
        return

    # --------------------------------------------------------------
    #   2️⃣  Log the same user in using the **exact** PIN printed above
    # --------------------------------------------------------------
    _h("Logging in with the freshly‑generated PIN")
    success, login_msg, token = am.login("anu", pin)   # username is lower‑cased internally
    print(f"login → success={success}, msg={login_msg}, token={token}")

    # --------------------------------------------------------------
    #   3️⃣  (Optional) Verify the session token works
    # --------------------------------------------------------------
    if success:
        _h("Validating the session token")
        user_info = am.validate_session(token)
        print("validate_session →", user_info)


# ----------------------------------------------------------------------
# 5️⃣  Run the coroutine when the script is executed
# ----------------------------------------------------------------------
if __name__ == "__main__":
    asyncio.run(main())
