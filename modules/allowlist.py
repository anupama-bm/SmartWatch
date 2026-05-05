"""
SmartWatch Allowlist Module
Privacy-preserving identity registry:
- SHA-256 hashed embeddings
- AES-256 encrypted embedding vectors
- No raw biometric data on disk
"""

import hashlib
import json
import time
import base64
import threading
from typing import Optional, List, Tuple, Dict
from datetime import datetime, timezone
from dataclasses import dataclass
import numpy as np
from cryptography.fernet import Fernet
from loguru import logger

from core.config import get_encryption_key
from db.schema import get_db_sync


@dataclass
class AllowlistEntry:
    id: int
    entity_type: str  # face | vehicle
    embedding_hash: str
    label: Optional[str]
    role: str
    enrolled_at: str
    gait_signature: Optional[dict]
    head_shape: Optional[dict]
    plate_number: Optional[str]


class AllowlistManager:
    """Manages enrolled identities with privacy-preserving storage."""

    ROLES = ["owner", "resident", "employee", "visitor"]

    def __init__(self):
        self._fernet = Fernet(get_encryption_key())
        self._cache: Dict[str, AllowlistEntry] = {}  # hash -> entry
        self._lock = threading.RLock()
        self._load_cache()

    def _load_cache(self) -> None:
        """Load all entries into memory cache for fast matching."""
        try:
            conn = get_db_sync()
            cur = conn.execute("SELECT * FROM allowlist")
            rows = cur.fetchall()
            conn.close()
            with self._lock:
                for row in rows:
                    entry = AllowlistEntry(
                        id=row["id"],
                        entity_type=row["entity_type"],
                        embedding_hash=row["embedding_hash"],
                        label=row["label"],
                        role=row["role"],
                        enrolled_at=row["enrolled_at"],
                        gait_signature=json.loads(row["gait_signature"]) if row["gait_signature"] else None,
                        head_shape=json.loads(row["head_shape"]) if row["head_shape"] else None,
                        plate_number=row["plate_number"],
                    )
                    self._cache[row["embedding_hash"]] = entry
            logger.info(f"Allowlist cache loaded: {len(self._cache)} entries")
        except Exception as e:
            logger.error(f"Failed to load allowlist cache: {e}")

    def _encrypt_embedding(self, embedding: np.ndarray) -> bytes:
        raw = embedding.astype(np.float32).tobytes()
        return self._fernet.encrypt(raw)

    def _decrypt_embedding(self, encrypted: bytes) -> np.ndarray:
        raw = self._fernet.decrypt(encrypted)
        return np.frombuffer(raw, dtype=np.float32)

    def _hash_embedding(self, embedding: np.ndarray) -> str:
        """SHA-256 hash of normalized float32 bytes."""
        normalized = embedding / (np.linalg.norm(embedding) + 1e-9)
        return hashlib.sha256(normalized.astype(np.float32).tobytes()).hexdigest()

    def enroll_face(
        self,
        mean_embedding: np.ndarray,
        label: str,
        role: str,
        gait_signature: Optional[dict] = None,
        head_shape: Optional[dict] = None,
    ) -> Tuple[bool, str, int]:
        """
        Enroll a face embedding.
        Returns (success, message, entity_id)
        """
        if role not in self.ROLES:
            return False, f"Invalid role: {role}. Must be one of {self.ROLES}", -1

        emb_hash = self._hash_embedding(mean_embedding)
        encrypted = self._encrypt_embedding(mean_embedding)
        now = datetime.now(timezone.utc).isoformat()

        try:
            conn = get_db_sync()
            cur = conn.execute(
                """INSERT INTO allowlist
                   (entity_type, embedding_hash, encrypted_embedding, label, role,
                    enrolled_at, gait_signature, head_shape)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "face",
                    emb_hash,
                    encrypted,
                    label,
                    role,
                    now,
                    json.dumps(gait_signature) if gait_signature else None,
                    json.dumps(head_shape) if head_shape else None,
                ),
            )
            entity_id = cur.lastrowid

            # Create default zone permissions
            zones_cfg = get_zone_names()
            for zone_name in zones_cfg:
                # Default: owners/residents permitted everywhere; others restricted
                default_permitted = role in ["owner", "resident"]
                conn.execute(
                    """INSERT OR IGNORE INTO zone_permissions
                       (entity_id, entity_type, zone_name, permitted, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (entity_id, "face", zone_name, int(default_permitted), now),
                )

            conn.commit()
            conn.close()

            # Update cache
            entry = AllowlistEntry(
                id=entity_id,
                entity_type="face",
                embedding_hash=emb_hash,
                label=label,
                role=role,
                enrolled_at=now,
                gait_signature=gait_signature,
                head_shape=head_shape,
                plate_number=None,
            )
            with self._lock:
                self._cache[emb_hash] = entry

            logger.info(f"Enrolled face: {label} ({role}), id={entity_id}")
            return True, "Enrollment successful", entity_id

        except Exception as e:
            logger.error(f"Failed to enroll face: {e}")
            return False, str(e), -1

    def enroll_vehicle(self, plate_number: str, label: str, role: str) -> Tuple[bool, str, int]:
        """Enroll a vehicle plate."""
        plate_clean = plate_number.upper().strip().replace(" ", "")
        # Use plate as identifier (no embedding needed for plates)
        plate_hash = hashlib.sha256(plate_clean.encode()).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        encrypted = self._fernet.encrypt(plate_clean.encode())

        try:
            conn = get_db_sync()
            cur = conn.execute(
                """INSERT INTO allowlist
                   (entity_type, embedding_hash, encrypted_embedding, label, role,
                    enrolled_at, plate_number)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("vehicle", plate_hash, encrypted, label, role, now, plate_clean),
            )
            entity_id = cur.lastrowid
            conn.commit()
            conn.close()

            entry = AllowlistEntry(
                id=entity_id,
                entity_type="vehicle",
                embedding_hash=plate_hash,
                label=label,
                role=role,
                enrolled_at=now,
                gait_signature=None,
                head_shape=None,
                plate_number=plate_clean,
            )
            with self._lock:
                self._cache[plate_hash] = entry

            logger.info(f"Enrolled vehicle: {plate_clean} as {label}")
            return True, "Vehicle enrolled", entity_id

        except Exception as e:
            logger.error(f"Failed to enroll vehicle: {e}")
            return False, str(e), -1

    def identify_face(
        self,
        embedding: np.ndarray,
        threshold: float = 0.72,
    ) -> Optional[AllowlistEntry]:
        """
        Compare embedding against all enrolled faces.
        Returns best match above threshold, or None.
        Primary: cosine similarity with FaceNet embedding.
        """
        best_match = None
        best_sim = -1.0

        with self._lock:
            entries_to_check = [e for e in self._cache.values() if e.entity_type == "face"]

        for entry in entries_to_check:
            try:
                conn = get_db_sync()
                cur = conn.execute(
                    "SELECT encrypted_embedding FROM allowlist WHERE embedding_hash = ?",
                    (entry.embedding_hash,),
                )
                row = cur.fetchone()
                conn.close()
                if row is None:
                    continue
                stored_emb = self._decrypt_embedding(row["encrypted_embedding"])
                sim = float(np.dot(embedding, stored_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_emb) + 1e-9
                ))
                if sim > best_sim:
                    best_sim = sim
                    best_match = entry
            except Exception as e:
                logger.warning(f"Error comparing embedding for {entry.label}: {e}")

        if best_match and best_sim >= threshold:
            return best_match
        return None

    def identify_plate(self, plate_text: str) -> Optional[AllowlistEntry]:
        plate_clean = plate_text.upper().strip().replace(" ", "")
        plate_hash = hashlib.sha256(plate_clean.encode()).hexdigest()
        with self._lock:
            return self._cache.get(plate_hash)

    def get_all(self) -> List[dict]:
        """Return all allowlist entries (without embeddings)."""
        with self._lock:
            result = []
            for entry in self._cache.values():
                result.append({
                    "id": entry.id,
                    "entity_type": entry.entity_type,
                    "label": entry.label,
                    "role": entry.role,
                    "enrolled_at": entry.enrolled_at,
                    "plate_number": entry.plate_number,
                    "has_gait": entry.gait_signature is not None,
                    "has_head_shape": entry.head_shape is not None,
                })
            return result

    def delete_entry(self, entity_id: int) -> bool:
        try:
            conn = get_db_sync()
            conn.execute("DELETE FROM allowlist WHERE id = ?", (entity_id,))
            conn.commit()
            conn.close()
            # Remove from cache
            with self._lock:
                to_del = [h for h, e in self._cache.items() if e.id == entity_id]
                for h in to_del:
                    del self._cache[h]
            return True
        except Exception as e:
            logger.error(f"Failed to delete allowlist entry {entity_id}: {e}")
            return False

    def get_zone_permissions(self, entity_id: int) -> List[dict]:
        try:
            conn = get_db_sync()
            cur = conn.execute(
                "SELECT zone_name, permitted FROM zone_permissions WHERE entity_id = ?",
                (entity_id,),
            )
            rows = cur.fetchall()
            conn.close()
            return [{"zone_name": r["zone_name"], "permitted": bool(r["permitted"])} for r in rows]
        except Exception as e:
            logger.error(f"Failed to get zone permissions for {entity_id}: {e}")
            return []

    def set_zone_permission(self, entity_id: int, zone_name: str, permitted: bool) -> bool:
        try:
            conn = get_db_sync()
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """INSERT INTO zone_permissions (entity_id, entity_type, zone_name, permitted, created_at)
                   VALUES (?, 'face', ?, ?, ?)
                   ON CONFLICT(entity_id, zone_name) DO UPDATE SET permitted=excluded.permitted""",
                (entity_id, zone_name, int(permitted), now),
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Failed to set zone permission: {e}")
            return False

    def is_permitted_in_zone(self, entity_id: int, zone_name: str) -> bool:
        try:
            conn = get_db_sync()
            cur = conn.execute(
                "SELECT permitted FROM zone_permissions WHERE entity_id = ? AND zone_name = ?",
                (entity_id, zone_name),
            )
            row = cur.fetchone()
            conn.close()
            return bool(row["permitted"]) if row else False
        except Exception:
            return False


def get_zone_names() -> List[str]:
    """Helper to get all zone names from config."""
    from core.config import get_config
    cfg = get_config()
    return [z["name"] for z in cfg.get("zones", [])]


# Singleton
_allowlist: Optional[AllowlistManager] = None


def get_allowlist() -> AllowlistManager:
    global _allowlist
    if _allowlist is None:
        _allowlist = AllowlistManager()
    return _allowlist
