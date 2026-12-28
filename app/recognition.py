"""Face detection and recognition, kept as two separate steps.

Detection answers "where are the faces?": YOLOv8 finds people, then dlib's HOG detector looks for a
face inside each person. Recognition answers "whose face is it?": each face becomes a 128-number
embedding, and the nearest registered embedding wins if it is close enough.
"""

import importlib.util
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # left, top, right, bottom


@dataclass(frozen=True)
class Match:
    index: int | None  # position in the known embeddings, or None for an unknown face
    distance: float


def match(embedding: np.ndarray, known: np.ndarray, max_distance: float) -> Match:
    """The nearest registered face, or unknown when even that one is too far away."""
    if len(known) == 0:
        return Match(None, float("inf"))
    distances = np.linalg.norm(known - embedding, axis=1)
    best = int(np.argmin(distances))
    return Match(best if distances[best] <= max_distance else None, float(distances[best]))


class FaceEngine:
    """Loads its models on first use, so the web app starts quickly and tests don't need them."""

    def __init__(self, yolo_model: str = "yolov8n.pt") -> None:
        self.yolo_model = yolo_model
        self._loaded = False
        self._lock = threading.Lock()  # the models aren't safe to share between threads

    def _load(self) -> None:
        if self._loaded:
            return
        import dlib
        from ultralytics import YOLO

        folder = Path(importlib.util.find_spec("face_recognition_models").submodule_search_locations[0]) / "models"
        self._hog = dlib.get_frontal_face_detector()
        self._landmarks = dlib.shape_predictor(str(folder / "shape_predictor_5_face_landmarks.dat"))
        self._encoder = dlib.face_recognition_model_v1(str(folder / "dlib_face_recognition_resnet_model_v1.dat"))
        self._yolo = YOLO(self.yolo_model)
        self._rectangle = dlib.rectangle
        self._loaded = True

    def people(self, frame: np.ndarray) -> list[Box]:
        with self._lock:
            self._load()
            result = self._yolo.predict(frame, classes=[0], conf=0.4, verbose=False)[0]
        return [tuple(int(v) for v in box) for box in result.boxes.xyxy.tolist()]

    def faces(self, frame: np.ndarray) -> list[Box]:
        """Search the head area of each person, enlarged. That finds smaller faces than one pass over the frame."""
        found: list[Box] = []
        for left, top, right, bottom in self.people(frame):
            width, height = right - left, bottom - top
            # A close-up shows only head and shoulders, so search all of it. Standing, the head is near the top.
            depth = height if height < 1.6 * width else round(0.45 * height)
            x, y = max(left - width // 10, 0), max(top - height // 20, 0)
            region = frame[y : top + depth, x : right + width // 10]
            if min(region.shape[:2]) < 20:
                continue
            scale = min(max(320 / region.shape[1], 0.25), 3.0)
            for box in self._hog_boxes(cv2.resize(region, None, fx=scale, fy=scale)):
                face = tuple(round(v / scale) + offset for v, offset in zip(box, (x, y, x, y), strict=True))
                if all(iou(face, other) < 0.4 for other in found):
                    found.append(face)
        return found

    def faces_whole_frame(self, frame: np.ndarray) -> list[Box]:
        """HOG over the full picture. Used for registration photos, which may be tight crops of a face."""
        return self._hog_boxes(frame)

    def _hog_boxes(self, image: np.ndarray) -> list[Box]:
        with self._lock:
            self._load()
            boxes = self._hog(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 1)
        height, width = image.shape[:2]
        return [(max(b.left(), 0), max(b.top(), 0), min(b.right(), width), min(b.bottom(), height)) for b in boxes]

    def embed(self, frame: np.ndarray, box: Box) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self._lock:
            self._load()
            landmarks = self._landmarks(rgb, self._rectangle(*box))
            return np.array(self._encoder.compute_face_descriptor(rgb, landmarks))

    def embed_registration(self, frame: np.ndarray) -> np.ndarray:
        longest = max(frame.shape[:2])
        if longest > 1280:
            frame = cv2.resize(frame, None, fx=1280 / longest, fy=1280 / longest, interpolation=cv2.INTER_AREA)
        faces = self.faces_whole_frame(frame)
        if len(faces) != 1:
            problem = "No face was found" if not faces else f"{len(faces)} faces were found"
            raise ValueError(f"{problem}. Use a clear photo of one person facing the camera.")
        return self.embed(frame, faces[0])


def iou(a: Box, b: Box) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)
