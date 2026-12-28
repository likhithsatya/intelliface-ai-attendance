import logging
import threading
from collections import Counter

import cv2
import numpy as np
from flask import Flask

from app import database, people
from app.recognition import match

log = logging.getLogger(__name__)
GREEN, AMBER, RED = (60, 160, 40), (0, 150, 240), (40, 40, 220)


class AttendanceCamera:
    """One background thread reads the camera and marks attendance. Any number of viewers share its picture."""

    def __init__(self, app: Flask) -> None:
        self.app = app
        self.error = ""
        self._frame: bytes | None = None
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._start_lock:
            if self.running:
                return
            source = str(self.app.config["CAMERA_SOURCE"])
            capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if not capture.isOpened():
                raise RuntimeError("The camera could not be opened. Check that it is connected and allowed.")
            self.error = ""
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(capture,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self, capture: cv2.VideoCapture) -> None:
        streak: Counter = Counter()
        try:
            with self.app.app_context():
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        self.error = "The camera stopped sending pictures."
                        break
                    annotated = self.process(frame, streak)
                    encoded, buffer = cv2.imencode(".jpg", annotated)
                    if encoded:
                        with self._changed:
                            self._frame = buffer.tobytes()
                            self._changed.notify_all()
        except Exception:
            log.exception("camera worker failed")
            self.error = "Recognition stopped because of an error. See the server log."
        finally:
            capture.release()
            with self._changed:
                self._frame = None
                self._changed.notify_all()

    def process(self, frame: np.ndarray, streak: Counter) -> np.ndarray:
        """Recognize everyone in one frame. A person must match in several frames in a row to be marked."""
        engine = self.app.extensions["engine"]
        rows, known = people.known_faces()
        needed = self.app.config["CONFIRM_FRAMES"]
        seen, output = set(), frame.copy()
        for box in engine.faces(frame):
            result = match(engine.embed(frame, box), known, self.app.config["MATCH_DISTANCE"])
            if result.index is None:
                label, color = "Unknown", RED
            else:
                person = rows[result.index]
                seen.add(person["id"])
                streak[person["id"]] += 1
                confirmed = streak[person["id"]] >= needed
                label, color = person["name"], GREEN if confirmed else AMBER
                if confirmed and database.mark_attendance(person["id"], result.distance):
                    log.info("attendance person=%s distance=%.3f", person["id"], result.distance)
            left, top, right, bottom = box
            cv2.rectangle(output, (left, top), (right, bottom), color, 2)
            cv2.putText(output, label, (left, max(top - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        for person_id in set(streak) - seen:
            del streak[person_id]
        return output

    def frames(self):
        while self.running:
            with self._changed:
                self._changed.wait(timeout=2)
                frame = self._frame
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
