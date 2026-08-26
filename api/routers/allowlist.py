"""Allowlist REST API Router"""

from typing import Optional, List
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel

from modules.allowlist import get_allowlist

router = APIRouter()


class ZonePermissionUpdate(BaseModel):
    zone_name: str
    permitted: bool


@router.get("/allowlist")
async def list_allowlist():
    al = get_allowlist()
    return {"entries": al.get_all()}


@router.delete("/allowlist/{entity_id}")
async def delete_allowlist_entry(entity_id: int):
    al = get_allowlist()
    # Check existence first
    entries = al.get_all()
    if not any(e["id"] == entity_id for e in entries):
        raise HTTPException(status_code=404, detail="Entry not found")
    success = al.delete_entry(entity_id)
    if not success:
        raise HTTPException(status_code=500, detail="Delete failed")
    return {"success": True}


@router.get("/allowlist/{entity_id}/permissions")
async def get_permissions(entity_id: int):
    al = get_allowlist()
    perms = al.get_zone_permissions(entity_id)
    return {"entity_id": entity_id, "permissions": perms}


@router.post("/allowlist/{entity_id}/permissions")
async def set_permission(entity_id: int, update: ZonePermissionUpdate):
    al = get_allowlist()
    success = al.set_zone_permission(entity_id, update.zone_name, update.permitted)
    return {"success": success}


@router.post("/allowlist/vehicle")
async def enroll_vehicle(
    plate_number: str,
    label: str,
    role: str = "visitor",
):
    al = get_allowlist()
    success, msg, entity_id = al.enroll_vehicle(plate_number, label, role)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "entity_id": entity_id, "message": msg}
