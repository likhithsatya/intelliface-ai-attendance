from __future__ import annotations

import threading
from typing import Callable

import cv2

from app.services.recognition import FaceRecognitionService, KnownFace


class AttendanceCamera:
    """Small webcam wrapper that streams JPEG frames and reports matches."""

    def __init__(self, recognition: FaceRecognitionService) -> None:
        self.recognition = recognition
        self._lock = threading.Lock()
        self._capture: cv2.VideoCapture | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self, camera_index: int = 0) -> None:
        with self._lock:
            if self._running:
                return
            self._capture = cv2.VideoCapture(camera_index)
            if not self._capture.isOpened():
                self._capture = None
                raise RuntimeError("Could not open webcam. Check camera permissions and camera index.")
            self._running = True

    def stop(self) -> None:
        with self._lock:
            self._running = False
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    def frames(self, known_faces_provider: Callable[[], list[KnownFace]], on_match: Callable[[KnownFace], None]):
        while self._running and self._capture is not None:
            ok, frame = self._capture.read()
            if not ok:
                break

            known_faces = known_faces_provider()
            frame, matches = self.recognition.detect_and_match(frame, known_faces)
            for match in matches:
                on_match(match)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"

        self.stop()
