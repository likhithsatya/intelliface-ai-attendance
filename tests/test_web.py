import sqlite3

import pytest

from app import create_app, database, people
from tests.conftest import GREEN, PASSWORD, RED, ColorEngine


@pytest.mark.parametrize("path", ["/", "/register", "/camera", "/attendance", "/attendance/export", "/video-feed"])
def test_pages_need_a_login(app, path):
    assert app.test_client().get(path).headers["Location"] == "/login"


def test_pages_open_after_login(client, register):
    register("Asha", "E1")
    for path in ("/", "/register", "/camera", "/attendance"):
        assert client.get(path).status_code == 200
    assert client.get("/video-feed").status_code == 409


def test_login_is_refused_and_then_locked(app):
    client = app.test_client()
    for _ in range(5):
        assert client.post("/login", data={"username": "admin", "password": "wrong"}).status_code == 200
    assert client.post("/login", data={"username": "admin", "password": PASSWORD}).status_code == 429


def test_forms_need_a_csrf_token(tmp_path):
    app = create_app({"DATABASE": tmp_path / "a.db", "SECRET_KEY": "x", "EMBEDDING_KEY": "A" * 43 + "="}, ColorEngine())
    assert app.test_client().post("/login", data={}).status_code == 400


def test_weak_admin_password_is_refused(app):
    result = app.test_cli_runner().invoke(args=["create-admin", "bob", "--password", "short"])
    assert result.exit_code != 0 and "at least 10" in result.output


def test_face_data_is_encrypted_at_rest(app, register):
    register("Asha", "E1")
    stored = database.list_people()[0]["embedding"]
    _, known = people.known_faces()
    assert known.shape == (1, 128)
    assert known[0].tobytes() not in stored


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (("Asha again", "E2", RED), b"already registered as Asha"),
        (("Ben", "E1", GREEN), b"already in use"),
        (("Ben", "E2", GREEN, "no"), b"has to agree"),
        (("", "E2", GREEN), b"Enter a name"),
        (("Ben", "E2", (0, 0, 0)), b"No face was found"),
    ],
)
def test_bad_registrations_are_refused(register, second, message):
    register("Asha", "E1", RED)
    response = register(*second)
    assert response.status_code == 400 and message in response.data
    assert len(database.list_people()) == 1


def test_file_that_is_not_a_picture(client):
    import io

    data = {"name": "A", "person_id": "1", "consent": "yes", "photo": (io.BytesIO(b"hello"), "a.png")}
    assert b"isn&#39;t a picture" in client.post("/register", data=data).data


def test_deleting_a_person_removes_their_records(client, register):
    register("Asha", "E1")
    row = database.list_people()[0]["id"]
    database.mark_attendance(row, 0.2)
    client.post(f"/people/{row}/delete")
    assert database.get_db().execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 0
    assert client.post(f"/people/{row}/delete").status_code == 404


def test_search_filters_and_export(client, register):
    register("Asha", "E_1", RED)
    register("=HYPERLINK()", "E21", GREEN)
    for person in database.list_people():
        database.mark_attendance(person["id"], 0.25)
    assert len(database.search_attendance("e_1")) == 1  # the underscore is not a wildcard
    assert len(database.search_attendance(start="2999-01-01")) == 0
    text = client.get("/attendance/export").text
    assert "'=HYPERLINK()" in text and "0.250" in text
    assert client.get("/attendance?start=yesterday").status_code == 400


def test_database_refuses_records_for_unknown_people(app):
    with pytest.raises(sqlite3.IntegrityError):
        database.mark_attendance(999, 0.1)


def test_wrong_key_is_reported(app, register):
    from cryptography.fernet import Fernet

    register("Asha", "E1")
    app.extensions["cipher"] = Fernet(Fernet.generate_key())
    with pytest.raises(RuntimeError, match="can't be decrypted"):
        people.known_faces()
