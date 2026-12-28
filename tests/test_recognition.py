import cv2
import numpy as np
import pytest

from app.recognition import FaceEngine, iou, match
from eval.recognition import score


def test_nearest_face_wins_within_the_limit():
    known = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert match(np.array([0.9, 0.0]), known, 0.5).index == 1
    assert match(np.array([0.9, 0.0]), known, 0.5).distance == pytest.approx(0.1)


def test_far_faces_and_empty_registers_are_unknown():
    assert match(np.array([5.0, 0.0]), np.array([[0.0, 0.0]]), 0.5).index is None
    assert match(np.array([0.0, 0.0]), np.empty((0, 2)), 0.5).index is None


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_score_separates_names_strangers_and_unknowns():
    people = {"a": [np.zeros(2), np.array([0.1, 0])], "b": [np.array([9.0, 0]), np.array([0.2, 0])]}
    result = score(people, 0.5)
    assert (result["recognized"], result["strangers_accepted"]) == (1.0, 0.5)


@pytest.mark.model
def test_real_models_recognize_the_same_face_and_reject_another():
    from ultralytics.utils import ASSETS

    engine = FaceEngine()
    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    faces = engine.faces(frame)
    assert len(faces) == 2
    first, second = (engine.embed(frame, box) for box in faces)
    again = engine.embed(cv2.convertScaleAbs(frame, alpha=0.8), faces[0])
    assert match(again, np.array([second, first]), 0.5).index == 1
    assert match(first, np.array([second]), 0.5).index is None
    with pytest.raises(ValueError, match="2 faces"):
        engine.embed_registration(frame)
