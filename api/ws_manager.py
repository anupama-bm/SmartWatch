"""
SmartWatch WebSocket Manager
Broadcasts EventQueue to all connected React clients
Channels:
  /ws/events      - detection events, alerts, VPD results
  /ws/frames/{cam_id} - MJPEG-over-WebSocket fallback
"""

import asyncio
import json
import time
from typing import Dict, Set, Optional, Any
from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger


class ConnectionManager:
    """Manages WebSocket connections with event broadcasting."""

    def __init__(self, event_buffer_size: int = 100):
        self._event_connections: Set[WebSocket] = set()
        self._frame_connections: Dict[str, Set[WebSocket]] = {}  # cam_id -> connections
        self._lock = asyncio.Lock()
        self._event_buffer: list = []
        self._buffer_size = event_buffer_size

    async def connect_events(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._event_connections.add(ws)
        # Replay buffered events (up to last 100)
        if self._event_buffer:
            replay = self._event_buffer[-50:]
            for event in replay:
                try:
                    await ws.send_text(json.dumps({"type": "replay", "data": event}))
                except Exception:
                    break
        logger.info(f"Event WS connected. Total: {len(self._event_connections)}")

    async def disconnect_events(self, ws: WebSocket) -> None:
        async with self._lock:
            self._event_connections.discard(ws)
        logger.info(f"Event WS disconnected. Total: {len(self._event_connections)}")

    async def connect_frames(self, ws: WebSocket, cam_id: str) -> None:
        await ws.accept()
        async with self._lock:
            if cam_id not in self._frame_connections:
                self._frame_connections[cam_id] = set()
            self._frame_connections[cam_id].add(ws)
        logger.info(f"Frame WS connected for {cam_id}")

    async def disconnect_frames(self, ws: WebSocket, cam_id: str) -> None:
        async with self._lock:
            if cam_id in self._frame_connections:
                self._frame_connections[cam_id].discard(ws)

    async def broadcast_event(self, event: dict) -> None:
        """Broadcast detection event to all connected clients."""
        # Buffer for replay
        self._event_buffer.append(event)
        if len(self._event_buffer) > self._buffer_size:
            self._event_buffer.pop(0)

        if not self._event_connections:
            return

        message = json.dumps({"type": "event", "data": event, "ts": time.time()})
        dead = set()
        async with self._lock:
            connections = list(self._event_connections)

        for ws in connections:
            try:
                await asyncio.wait_for(ws.send_text(message), timeout=0.1)
            except asyncio.TimeoutError:
                logger.warning("WebSocket send timeout")
            except Exception:
                dead.add(ws)

        if dead:
            async with self._lock:
                for ws in dead:
                    self._event_connections.discard(ws)

    async def broadcast_frame(self, cam_id: str, jpeg_bytes: bytes) -> None:
        """Broadcast JPEG frame to connected frame subscribers for this camera."""
        if cam_id not in self._frame_connections:
            return
        dead = set()
        async with self._lock:
            connections = list(self._frame_connections.get(cam_id, set()))

        for ws in connections:
            try:
                await asyncio.wait_for(ws.send_bytes(jpeg_bytes), timeout=0.2)
            except asyncio.TimeoutError:
                pass
            except Exception:
                dead.add(ws)

        if dead:
            async with self._lock:
                if cam_id in self._frame_connections:
                    for ws in dead:
                        self._frame_connections[cam_id].discard(ws)

    async def broadcast_alert(self, alert: dict) -> None:
        """Broadcast high-priority alert (same channel as events but typed differently)."""
        message = json.dumps({"type": "alert", "data": alert, "ts": time.time()})
        dead = set()
        async with self._lock:
            connections = list(self._event_connections)

        for ws in connections:
            try:
                await asyncio.wait_for(ws.send_text(message), timeout=0.1)
            except Exception:
                dead.add(ws)

        if dead:
            async with self._lock:
                for ws in dead:
                    self._event_connections.discard(ws)

    def get_connection_count(self) -> dict:
        return {
            "event_connections": len(self._event_connections),
            "frame_connections": {
                cam_id: len(conns)
                for cam_id, conns in self._frame_connections.items()
            },
        }


# Global event queue for thread-safe communication from sync threads
import queue as _queue

_event_queue: _queue.Queue = _queue.Queue(maxsize=500)
_ws_manager: Optional[ConnectionManager] = None


def get_ws_manager() -> ConnectionManager:
    global _ws_manager
    if _ws_manager is None:
        _ws_manager = ConnectionManager()
    return _ws_manager


def push_event_to_ws(event: dict) -> None:
    """Called from sync background threads to push events to WS."""
    try:
        _event_queue.put_nowait(event)
    except _queue.Full:
        try:
            _event_queue.get_nowait()
        except _queue.Empty:
            pass
        _event_queue.put_nowait(event)


async def ws_event_dispatcher(manager: ConnectionManager) -> None:
    """Async task: drains the event queue and broadcasts via WebSocket."""
    while True:
        try:
            # Drain up to 10 events per iteration
            count = 0
            while count < 10:
                try:
                    event = _event_queue.get_nowait()
                    await manager.broadcast_event(event)
                    count += 1
                except _queue.Empty:
                    break
            await asyncio.sleep(0.005)  # ~200Hz drain rate
        except Exception as e:
            logger.error(f"WS dispatcher error: {e}")
            await asyncio.sleep(0.1)


async def mjpeg_frame_pusher(manager: ConnectionManager) -> None:
    """Async task: pushes MJPEG frames to subscribed WebSocket clients."""
    from modules.video_manager import get_video_manager
    vm = get_video_manager()

    while True:
        try:
            for cam_id in list(manager._frame_connections.keys()):
                if not manager._frame_connections.get(cam_id):
                    continue
                jpeg = vm.get_latest_jpeg(cam_id)
                if jpeg:
                    await manager.broadcast_frame(cam_id, jpeg)
            await asyncio.sleep(0.1)  # 10 FPS
        except Exception as e:
            logger.error(f"MJPEG pusher error: {e}")
            await asyncio.sleep(0.5)
