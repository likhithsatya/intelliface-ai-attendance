from collections import Counter

import pytest

from app import database
from app.camera import AttendanceCamera
from tests.conftest import BLUE, GREEN, RED, picture


def show(app, *frames):
    camera, streak = app.extensions["camera"], Counter()
    for colors in frames:
        camera.process(picture(*colors), streak)
    return [row["name"] for row in database.search_attendance()]


def test_marked_only_after_enough_frames_in_a_row(app, register):
    register("Asha", "E1", RED)
    assert show(app, [RED], [RED], [], [RED], [RED]) == []
    assert show(app, [RED], [RED], [RED]) == ["Asha"]


def test_marked_once_a_day(app, register):
    register("Asha", "E1", RED)
    assert show(app, *[[RED]] * 10) == ["Asha"]
    assert database.mark_attendance(database.list_people()[0]["id"], 0.1) is False


def test_several_people_and_a_stranger(app, register):
    register("Asha", "E1", RED)
    register("Ben", "E2", GREEN)
    assert sorted(show(app, *[[RED, GREEN, BLUE]] * 3)) == ["Asha", "Ben"]


def test_worker_reads_a_source_and_stops_cleanly(app, register, tmp_path):
    import cv2

    register("Asha", "E1", RED)
    path = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 120))
    for _ in range(8):
        writer.write(picture(RED))
    writer.release()
    app.config["CAMERA_SOURCE"] = str(path)
    camera = AttendanceCamera(app)
    camera.start()
    camera._thread.join(timeout=10)
    assert not camera.running
    assert camera.error == "The camera stopped sending pictures."
    assert len(database.search_attendance()) == 1


def test_missing_camera_is_reported(app):
    app.config["CAMERA_SOURCE"] = "/nope.avi"
    with pytest.raises(RuntimeError, match="could not be opened"):
        app.extensions["camera"].start()
