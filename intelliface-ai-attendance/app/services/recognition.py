from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import face_recognition
except ImportError:  # pragma: no cover - depends on local machine setup
    face_recognition = None

from ultralytics import YOLO


@dataclass
class KnownFace:
    user_id: int
    person_id: str
    name: str
    encoding: np.ndarray


class FaceRecognitionService:
    """YOLOv8 detection plus face_recognition embedding matching."""

    def __init__(self, tolerance: float = 0.5, person_model_path: str = "yolov8n.pt", face_model_path: str | None = None) -> None:
        self.tolerance = tolerance
        # YOLOv8 is required for detection. yolov8n.pt detects people; a face model can be supplied too.
        self._person_model = YOLO(person_model_path)
        self._face_model = YOLO(face_model_path) if face_model_path else None

    @property
    def face_recognition_available(self) -> bool:
        return face_recognition is not None

    @property
    def yolo_available(self) -> bool:
        return True

    def encode_image(self, image_path: str | Path) -> bytes:
        if face_recognition is None:
            raise RuntimeError("face_recognition is not installed. Install requirements first.")

        image = face_recognition.load_image_file(str(image_path))
        locations = face_recognition.face_locations(image, model="hog")
        if not locations:
            raise ValueError("No face found in the uploaded image.")

        encodings = face_recognition.face_encodings(image, known_face_locations=locations)
        if not encodings:
            raise ValueError("Could not create a face encoding from this image.")

        return pickle.dumps(encodings[0])

    def load_known_faces(self, users) -> list[KnownFace]:
        known: list[KnownFace] = []
        for user in users:
            if user["face_encoding"]:
                known.append(
                    KnownFace(
                        user_id=int(user["id"]),
                        person_id=user["person_id"],
                        name=user["name"],
                        encoding=pickle.loads(user["face_encoding"]),
                    )
                )
        return known

    def detect_and_match(self, frame: np.ndarray, known_faces: list[KnownFace]) -> tuple[np.ndarray, list[KnownFace]]:
        """Annotate a video frame and return every known face detected in that frame."""
        if face_recognition is None:
            cv2.putText(frame, "Install face_recognition to enable matching", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame, []

        person_boxes = self._person_boxes(frame)
        face_locations = self._yolo_face_locations(frame)

        if not face_locations:
            rgb_frame_for_locations = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = self._face_locations(rgb_frame_for_locations)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        matches: list[KnownFace] = []

        known_encodings = [item.encoding for item in known_faces]

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            label = "Unknown"
            color = (0, 0, 255)

            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, face_encoding)
                best_index = int(np.argmin(distances))
                if distances[best_index] <= self.tolerance:
                    known = known_faces[best_index]
                    matches.append(known)
                    label = f"{known.name} ({known.person_id})"
                    color = (0, 180, 0)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        self._draw_person_boxes(frame, person_boxes)
        return frame, matches

    def _face_locations(self, rgb_frame: np.ndarray):
        # HOG is CPU-friendly and beginner-friendly. CNN can be used if dlib/CUDA is configured.
        return face_recognition.face_locations(rgb_frame, model="hog")

    def _person_boxes(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        boxes_out: list[tuple[int, int, int, int]] = []
        results = self._person_model.predict(frame, classes=[0], verbose=False, conf=0.45)
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                boxes_out.append((x1, y1, x2, y2))
        return boxes_out

    def _yolo_face_locations(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._face_model is None:
            return []

        locations: list[tuple[int, int, int, int]] = []
        results = self._face_model.predict(frame, verbose=False, conf=0.45)
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                left, top, right, bottom = [int(v) for v in box.xyxy[0].tolist()]
                locations.append((top, right, bottom, left))
        return locations

    def _draw_person_boxes(self, frame: np.ndarray, person_boxes: list[tuple[int, int, int, int]]) -> None:
        for x1, y1, x2, y2 in person_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 170, 0), 1)
            cv2.putText(frame, "YOLO person", (x1, max(y1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 170, 0), 1)
