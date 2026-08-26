"""
SmartWatch PIN Authentication System
- Cryptographically secure random 6-digit PIN generation
- bcrypt PIN hashing (never stored in plaintext)
- Session tokens with expiry
- Rate limiting / brute-force protection (5 attempts / 15 minutes)
"""

import os
import secrets
import hashlib
import threading
from typing import Optional, Tuple
from datetime import datetime, timezone, timedelta
from loguru import logger

# PIN hashing: direct bcrypt (works with bcrypt 4.x/5.x) with PBKDF2 fallback
# Avoids passlib compatibility issues with bcrypt>=4.0
try:
    import bcrypt as _bcrypt_lib
    _USE_BCRYPT = True
except ImportError:
    _USE_BCRYPT = False
    logger.warning("bcrypt not installed, using PBKDF2 for PIN hashing")


def _hash_pin(pin: str) -> str:
    """Hash a PIN. Uses bcrypt directly (not passlib) to avoid version conflicts."""
    if _USE_BCRYPT:
        # bcrypt requires bytes; 6-digit PIN is well within 72-byte limit
        salt = _bcrypt_lib.gensalt(rounds=12)
        return _bcrypt_lib.hashpw(pin.encode("utf-8"), salt).decode("utf-8")
    # PBKDF2-SHA256 fallback
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt.encode(), 260_000)
    return f"pbkdf2$sha256${salt}${dk.hex()}"


def _verify_pin(pin: str, pin_hash: str) -> bool:
    """Verify a PIN against its stored hash."""
    if pin_hash.startswith("pbkdf2"):
        # PBKDF2 path
        try:
            _, algo, salt, stored_hex = pin_hash.split("$")
            dk = hashlib.pbkdf2_hmac(algo, pin.encode(), salt.encode(), 260_000)
            return dk.hex() == stored_hex
        except Exception:
            return False
    if _USE_BCRYPT:
        try:
            return _bcrypt_lib.checkpw(pin.encode("utf-8"), pin_hash.encode("utf-8"))
        except Exception:
            return False
    return False
    if pin_hash.startswith("pbkdf2"):
        try:
            _, algo, salt, dk_hex = pin_hash.split('$')
            dk = hashlib.pbkdf2_hmac(algo, pin.encode(), salt.encode(), 260_000)
            return dk.hex() == dk_hex
        except Exception:
            return False
    return False


def generate_secure_pin(length: int = 6) -> str:
    """Generate a cryptographically secure numeric PIN."""
    return ''.join([str(secrets.randbelow(10)) for _ in range(length)])


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


# ─── Rate limiter ──────────────────────────────────────────────────────────

class RateLimiter:
    """In-memory rate limiter: max attempts per window per username/IP."""

    def __init__(self, max_attempts: int = 5, window_secs: int = 900):
        self._max = max_attempts
        self._window = window_secs
        self._lock = threading.Lock()
        # key -> list of attempt timestamps
        self._attempts: dict = {}

    def is_blocked(self, key: str) -> Tuple[bool, int]:
        """Returns (is_blocked, seconds_remaining)."""
        now = datetime.now(timezone.utc).timestamp()
        with self._lock:
            times = [t for t in self._attempts.get(key, [])
                     if now - t < self._window]
            self._attempts[key] = times
            if len(times) >= self._max:
                oldest = min(times)
                remaining = int(self._window - (now - oldest))
                return True, max(remaining, 0)
        return False, 0

    def record_attempt(self, key: str) -> None:
        now = datetime.now(timezone.utc).timestamp()
        with self._lock:
            if key not in self._attempts:
                self._attempts[key] = []
            self._attempts[key].append(now)

    def clear(self, key: str) -> None:
        with self._lock:
            self._attempts.pop(key, None)


_rate_limiter = RateLimiter(max_attempts=5, window_secs=900)


class AuthManager:
    """Manages user creation, PIN login, and session management."""

    SESSION_EXPIRY_HOURS = 24

    def create_user(self, username: str) -> Tuple[bool, str, Optional[str]]:
        """
        Create a new user with a randomly generated PIN.
        Returns (success, message, plain_pin)
        """
        from db.schema import get_db_sync
        username = username.strip().lower()
        if not username or len(username) < 2:
            return False, "Username must be at least 2 characters", None

        pin = generate_secure_pin()
        pin_hash = _hash_pin(pin)
        now = datetime.now(timezone.utc).isoformat()

        conn = get_db_sync()
        try:
            conn.execute(
                "INSERT INTO users (username, pin_hash, created_at) VALUES (?, ?, ?)",
                (username, pin_hash, now)
            )
            conn.commit()
            logger.info(f"User created: {username}")
            return True, f"User '{username}' created", pin
        except Exception as e:
            if "UNIQUE constraint" in str(e):
                return False, f"Username '{username}' already exists", None
            return False, str(e), None
        finally:
            try: conn.close()
            except: pass

    def login(
        self, username: str, pin: str, ip_address: str = "0.0.0.0"
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Authenticate user with PIN.
        Returns (success, message, session_token)
        """
        from db.schema import get_db_sync
        username = username.strip().lower()
        rate_key = f"{username}:{ip_address}"

        # Rate limit check
        blocked, remaining = _rate_limiter.is_blocked(rate_key)
        if blocked:
            return False, f"Too many attempts. Try again in {remaining}s.", None

        now = datetime.now(timezone.utc).isoformat()
        conn = get_db_sync()
        try:
            # Log attempt (separate minimal write, always committed)
            conn.execute(
                "INSERT INTO login_attempts (username, ip_address, success, attempted_at) VALUES (?, ?, 0, ?)",
                (username, ip_address, now)
            )
            conn.commit()

            # Fetch user
            row = conn.execute(
                "SELECT id, pin_hash, is_active FROM users WHERE username = ?",
                (username,)
            ).fetchone()

            if row is None:
                _rate_limiter.record_attempt(rate_key)
                return False, "Invalid username or PIN", None

            if not row["is_active"]:
                return False, "Account disabled", None

            if not _verify_pin(pin, row["pin_hash"]):
                _rate_limiter.record_attempt(rate_key)
                return False, "Invalid username or PIN", None

            # Success — create session
            token = generate_session_token()
            expires = (datetime.now(timezone.utc) + timedelta(hours=self.SESSION_EXPIRY_HOURS)).isoformat()
            conn.execute(
                "INSERT INTO auth_sessions (token, user_id, created_at, expires_at, ip_address) VALUES (?, ?, ?, ?, ?)",
                (token, row["id"], now, expires, ip_address)
            )
            conn.execute(
                "UPDATE users SET last_login = ? WHERE id = ?",
                (now, row["id"])
            )
            conn.execute(
                "UPDATE login_attempts SET success = 1 WHERE username = ? AND attempted_at = ?",
                (username, now)
            )
            conn.commit()
            _rate_limiter.clear(rate_key)
            logger.info(f"Login success: {username} from {ip_address}")
            return True, "Login successful", token

        except Exception as e:
            logger.error(f"Login error: {e}")
            return False, "Login error", None
            return False, "Login error", None
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def validate_session(self, token: str) -> Optional[dict]:
        """Returns user info if session is valid, else None."""
        from db.schema import get_db_sync
        if not token:
            return None
        now = datetime.now(timezone.utc).isoformat()
        conn = get_db_sync()
        try:
            row = conn.execute(
                """SELECT u.id, u.username, s.expires_at
                   FROM auth_sessions s JOIN users u ON s.user_id = u.id
                   WHERE s.token = ? AND s.expires_at > ? AND u.is_active = 1""",
                (token, now)
            ).fetchone()
            if row:
                return {"id": row["id"], "username": row["username"]}
            return None
        except Exception:
            return None
        finally:
            try: conn.close()
            except: pass

    def logout(self, token: str) -> bool:
        from db.schema import get_db_sync
        conn = get_db_sync()
        try:
            conn.execute("DELETE FROM auth_sessions WHERE token = ?", (token,))
            conn.commit()
            return True
        except Exception:
            return False
        finally:
            try: conn.close()
            except: pass

    def list_users(self) -> list:
        from db.schema import get_db_sync
        conn = get_db_sync()
        try:
            rows = conn.execute(
                "SELECT id, username, created_at, last_login, is_active FROM users ORDER BY id"
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []
        finally:
            try: conn.close()
            except: pass

    def reset_pin(self, username: str) -> Tuple[bool, str, Optional[str]]:
        """Reset a user's PIN, returning the new PIN."""
        from db.schema import get_db_sync
        new_pin = generate_secure_pin()
        pin_hash = _hash_pin(new_pin)
        conn = get_db_sync()
        try:
            cur = conn.execute(
                "UPDATE users SET pin_hash = ? WHERE username = ?",
                (pin_hash, username.lower())
            )
            conn.commit()
            if cur.rowcount == 0:
                return False, "User not found", None
            return True, f"PIN reset for '{username}'", new_pin
        except Exception as e:
            return False, str(e), None
        finally:
            try: conn.close()
            except: pass

    def deactivate_user(self, username: str) -> bool:
        from db.schema import get_db_sync
        conn = get_db_sync()
        try:
            conn.execute("UPDATE users SET is_active = 0 WHERE username = ?", (username.lower(),))
            conn.commit()
            return True
        except Exception:
            return False
        finally:
            try: conn.close()
            except: pass


# Singleton
_auth_manager: Optional[AuthManager] = None


def get_auth_manager() -> AuthManager:
    global _auth_manager
    if _auth_manager is None:
        _auth_manager = AuthManager()
    return _auth_manager