import io

import cv2
import numpy as np
import pytest

from app import create_app, database

PASSWORD = "correct horse battery"


class ColorEngine:
    """Stands in for the face models: a solid square is a face, and its color is its identity."""

    def faces(self, frame):
        mask = (frame.max(axis=2) > 60).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [(x, y, x + w, y + h) for x, y, w, h in map(cv2.boundingRect, contours) if w > 10]

    def embed(self, frame, box):
        left, top, right, bottom = box
        return np.resize(frame[(top + bottom) // 2, (left + right) // 2] / 255.0, 128) / 3

    def embed_registration(self, frame):
        faces = self.faces(frame)
        if len(faces) != 1:
            raise ValueError("No face was found.")
        return self.embed(frame, faces[0])


def picture(*colors) -> np.ndarray:
    frame = np.zeros((120, 320, 3), np.uint8)
    for i, color in enumerate(colors):
        frame[30:90, 20 + i * 100 : 80 + i * 100] = color
    return frame


def png(*colors) -> bytes:
    return cv2.imencode(".png", picture(*colors))[1].tobytes()


RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


@pytest.fixture
def app(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "SECRET_KEY": "test",
            "EMBEDDING_KEY": "MDEyMzQ1Njc4OTAxMjM0NTY3ODkwMTIzNDU2Nzg5MDE=",
            "DATABASE": tmp_path / "test.sqlite3",
        },
        engine=ColorEngine(),
    )
    from app import routes

    routes._failures.clear()
    with app.app_context():
        database.set_admin("admin", PASSWORD)
        yield app


@pytest.fixture
def client(app):
    client = app.test_client()
    client.post("/login", data={"username": "admin", "password": PASSWORD})
    return client


@pytest.fixture
def register(client):
    def add(name, person_id, color=RED, consent="yes"):
        data = {"name": name, "person_id": person_id, "photo": (io.BytesIO(png(color)), "a.png"), "consent": consent}
        return client.post("/register", data=data)

    return add
