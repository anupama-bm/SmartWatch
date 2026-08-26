"""
vpd_worker.py — runs P2Detector on a background thread for live cameras.
"""

from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

import numpy as np

from .detector_p2 import P2Detector, P2Prediction


class VPDWorker:
    def __init__(
        self,
        zone_name: Optional[str] = None,
        fps: float = 25.0,
        on_result: Optional[Callable[[P2Prediction], None]] = None,
        max_queue_size: int = 4,
    ) -> None:
        self.detector = P2Detector(zone_name=zone_name, fps=fps)
        self.on_result = on_result
        self._frame_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=max_queue_size)
        self._result_queue: "queue.Queue[P2Prediction]" = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.dropped_frames = 0
        self.processed_frames = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="VPDWorker")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def submit_frame(self, frame: np.ndarray) -> None:
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
                self.dropped_frames += 1
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def get_result(self, timeout: Optional[float] = None) -> Optional[P2Prediction]:
        try:
            return self._result_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                result = self.detector.predict_frame(frame)
                self.processed_frames += 1
            except Exception as exc:
                print(f"[VPDWorker] Error processing frame: {exc}")
                continue

            self._result_queue.put(result)
            if self.on_result:
                try:
                    self.on_result(result)
                except Exception as exc:
                    print(f"[VPDWorker] on_result callback error: {exc}")

    @property
    def drop_rate(self) -> float:
        total = self.processed_frames + self.dropped_frames
        return round(self.dropped_frames / total, 3) if total else 0.0