"""Zones REST API Router"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from modules.zone_engine import get_zone_engine

router = APIRouter()


class ZoneCreate(BaseModel):
    name: str
    cam_id: str
    polygon: List[List[float]]
    type: str = "general"
    violence_sensitivity: float = 0.72
    whitelist: List[str] = []


@router.get("/zones")
async def list_zones():
    ze = get_zone_engine()
    zones = []
    for name, zone in ze.zones.items():
        zones.append({
            "name": zone.name,
            "cam_id": zone.cam_id,
            "polygon": zone.polygon_norm,
            "type": zone.zone_type,
            "violence_sensitivity": zone.violence_sensitivity,
            "whitelist": zone.whitelist_roles,
        })
    return {"zones": zones}


@router.post("/zones")
async def create_zone(zone: ZoneCreate):
    ze = get_zone_engine()
    ze.upsert_zone(zone.dict())
    return {"success": True, "name": zone.name}


@router.put("/zones/{zone_name}")
async def update_zone(zone_name: str, zone: ZoneCreate):
    ze = get_zone_engine()
    data = zone.dict()
    data["name"] = zone_name
    ze.upsert_zone(data)
    return {"success": True, "name": zone_name}


@router.delete("/zones/{zone_name}")
async def delete_zone(zone_name: str):
    ze = get_zone_engine()
    success = ze.delete_zone(zone_name)
    if not success:
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"success": True}


@router.get("/zones/overlay/{cam_id}")
async def zone_overlay(cam_id: str, width: int = 1280, height: int = 720):
    ze = get_zone_engine()
    polygons = ze.get_zone_polygons_for_overlay(cam_id, width, height)
    return {"cam_id": cam_id, "zones": polygons}
