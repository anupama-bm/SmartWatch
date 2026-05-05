"""Authentication REST API Router"""

from fastapi import APIRouter, Request, HTTPException, Cookie, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

from modules.auth import get_auth_manager

router = APIRouter()


class CreateUserRequest(BaseModel):
    username: str


class LoginRequest(BaseModel):
    username: str
    pin: str


class ResetPinRequest(BaseModel):
    username: str


@router.post("/auth/users")
async def create_user(req: CreateUserRequest):
    """Create a new user and return their randomly generated PIN."""
    am = get_auth_manager()
    success, msg, pin = am.create_user(req.username)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {
        "success": True,
        "username": req.username.strip().lower(),
        "pin": pin,  # Returned once — must be saved by operator
        "message": msg,
        "note": "Save this PIN — it cannot be recovered. Use /auth/reset-pin to generate a new one.",
    }


@router.post("/auth/login")
async def login(req: LoginRequest, request: Request, response: Response):
    """Login with username + PIN. Returns session token."""
    am = get_auth_manager()
    ip = request.client.host if request.client else "0.0.0.0"
    success, msg, token = am.login(req.username, req.pin, ip)
    if not success:
        raise HTTPException(status_code=401, detail=msg)
    response.set_cookie(
        key="sw_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,
    )
    return {"success": True, "token": token, "message": msg}


@router.post("/auth/logout")
async def logout(sw_session: Optional[str] = Cookie(None), response: Response = None):
    if sw_session:
        get_auth_manager().logout(sw_session)
    if response:
        response.delete_cookie("sw_session")
    return {"success": True}


@router.get("/auth/me")
async def get_current_user(sw_session: Optional[str] = Cookie(None)):
    if not sw_session:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user = get_auth_manager().validate_session(sw_session)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid")
    return {"user": user}


@router.get("/auth/users")
async def list_users():
    """List all users (admin)."""
    return {"users": get_auth_manager().list_users()}


@router.post("/auth/reset-pin")
async def reset_pin(req: ResetPinRequest):
    """Reset a user's PIN and return a new one."""
    am = get_auth_manager()
    success, msg, new_pin = am.reset_pin(req.username)
    if not success:
        raise HTTPException(status_code=404, detail=msg)
    return {
        "success": True,
        "username": req.username,
        "new_pin": new_pin,
        "message": msg,
        "note": "Save this PIN — it cannot be recovered.",
    }


@router.post("/auth/users/{username}/deactivate")
async def deactivate_user(username: str):
    get_auth_manager().deactivate_user(username)
    return {"success": True, "username": username}
