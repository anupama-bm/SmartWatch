"""
SmartWatch FastAPI Backend v2
REST + WebSocket server with camera management, video analysis, and PIN auth
"""

import asyncio
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

from core.config import get_config, load_config
from db.schema import init_db
from api.ws_manager import get_ws_manager, ws_event_dispatcher, mjpeg_frame_pusher
from api.routers import events, allowlist, zones, enroll, query
from api.routers import config as config_router, stats, notifications
from api.routers import auth as auth_router, cameras as cameras_router
from api.routers import upload as upload_router
from api.routers import incidents as incidents_router
from api.routers import nlp_search

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    logger.info("SmartWatch API v2 starting up...")
    load_config()

    # Init database schema
    await init_db()

    # Run v2 migration (idempotent)
    try:
        from db.migrate_v2 import run_migration
        run_migration()
        logger.info("DB migration v2 complete")
    except Exception as e:
        logger.warning(f"Migration v2: {e}")

    # Start WebSocket dispatcher
    manager = get_ws_manager()
    asyncio.create_task(ws_event_dispatcher(manager))
    asyncio.create_task(mjpeg_frame_pusher(manager))
    logger.info("WebSocket dispatcher started")

    # Start notifier
    from modules.notifier import get_notifier
    notifier = get_notifier()
    notifier.start()
    logger.info("Notifier started")

    # Start video analysis pipeline
    from modules.analysis_engine import get_analysis_pipeline
    get_analysis_pipeline()
    logger.info("Analysis pipeline started")

    yield

    logger.info("SmartWatch API shutting down...")
    notifier.stop()


def create_app() -> FastAPI:
    cfg = load_config()
    app = FastAPI(
        title="SmartWatch AI Surveillance API",
        version="2.0.0",
        description="AI-Powered Smart CCTV Surveillance System",
        lifespan=lifespan,
    )

    # CORS
    origins = cfg.get("api", {}).get("cors_origins", ["http://localhost:5173"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # dev: allow all; restrict in prod
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Original routers (unchanged) ──────────────────────────────────
    app.include_router(events.router, prefix="/api", tags=["events"])
    app.include_router(allowlist.router, prefix="/api", tags=["allowlist"])
    app.include_router(zones.router, prefix="/api", tags=["zones"])
    app.include_router(enroll.router, prefix="/api", tags=["enrollment"])
    app.include_router(query.router, prefix="/api", tags=["query"])
    app.include_router(config_router.router, prefix="/api", tags=["config"])
    app.include_router(stats.router, prefix="/api", tags=["stats"])
    app.include_router(notifications.router, prefix="/api", tags=["notifications"])

    # ── New v2 routers ─────────────────────────────────────────────────
    app.include_router(auth_router.router, prefix="/api", tags=["auth"])
    app.include_router(cameras_router.router, prefix="/api", tags=["cameras"])
    app.include_router(upload_router.router, prefix="/api", tags=["upload"])
    app.include_router(incidents_router.router, prefix="/api", tags=["incidents"])
    app.include_router(nlp_search.router)

    # ── WebSocket endpoints ────────────────────────────────────────────
    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket):
        manager = get_ws_manager()
        await manager.connect_events(websocket)
        try:
            while True:
                try:
                    data = await asyncio.wait_for(websocket.receive_text(), timeout=30)
                    if data == "ping":
                        await websocket.send_text('{"type":"pong"}')
                except asyncio.TimeoutError:
                    await websocket.send_text('{"type":"heartbeat"}')
        except WebSocketDisconnect:
            await manager.disconnect_events(websocket)

    @app.websocket("/ws/frames/{cam_id}")
    async def ws_frames(websocket: WebSocket, cam_id: str):
        manager = get_ws_manager()
        await manager.connect_frames(websocket, cam_id)
        try:
            while True:
                await asyncio.sleep(30)
        except WebSocketDisconnect:
            await manager.disconnect_frames(websocket, cam_id)

    # ── Serve React SPA in production ─────────────────────────────────
    frontend_dist = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
    if os.path.exists(frontend_dist):
        app.mount("/assets", StaticFiles(directory=os.path.join(frontend_dist, "assets")), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            index = os.path.join(frontend_dist, "index.html")
            if os.path.exists(index):
                return FileResponse(index)
            return {"error": "Frontend not built. Run: cd frontend && npm run build"}

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": "2.0.0"}

    return app


app = create_app()
# source .venv/bin/activat