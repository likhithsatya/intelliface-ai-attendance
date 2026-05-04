import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

from flask import current_app, g


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    image_path TEXT NOT NULL,
    face_encoding BLOB,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    attendance_date TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Present',
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    UNIQUE(user_id, attendance_date)
);
"""


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(db_path)
        g.db.row_factory = sqlite3.Row
    return g.db


def close_db(_: Any = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(app) -> None:
    with app.app_context():
        db = get_db()
        db.executescript(SCHEMA)
        db.commit()
    app.teardown_appcontext(close_db)


def create_user(person_id: str, name: str, image_path: str, face_encoding: bytes | None) -> int:
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO users (person_id, name, image_path, face_encoding, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (person_id, name, image_path, face_encoding, datetime.now().isoformat(timespec="seconds")),
    )
    db.commit()
    return int(cursor.lastrowid)


def get_all_users() -> list[sqlite3.Row]:
    return get_db().execute("SELECT * FROM users ORDER BY name COLLATE NOCASE").fetchall()


def get_attendance_records() -> list[sqlite3.Row]:
    return get_db().execute(
        """
        SELECT attendance.id, users.name, users.person_id, attendance.attendance_date,
               attendance.timestamp, attendance.status
        FROM attendance
        JOIN users ON users.id = attendance.user_id
        ORDER BY attendance.timestamp DESC
        """
    ).fetchall()


def mark_attendance(user_id: int) -> tuple[bool, str]:
    """Insert today's attendance once. Returns (created, message)."""
    today = date.today().isoformat()
    timestamp = datetime.now().isoformat(timespec="seconds")
    try:
        get_db().execute(
            """
            INSERT INTO attendance (user_id, attendance_date, timestamp, status)
            VALUES (?, ?, ?, 'Present')
            """,
            (user_id, today, timestamp),
        )
        get_db().commit()
        return True, f"Attendance marked at {timestamp}"
    except sqlite3.IntegrityError:
        return False, "Attendance already marked for today"
