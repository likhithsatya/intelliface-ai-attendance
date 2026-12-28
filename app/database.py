import sqlite3
from datetime import datetime
from pathlib import Path

from flask import Flask, current_app, g
from werkzeug.security import check_password_hash, generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS admins (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL UNIQUE CHECK (length(person_id) BETWEEN 1 AND 40),
    name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 100),
    embedding BLOB NOT NULL,
    consented_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person INTEGER NOT NULL REFERENCES people (id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    time TEXT NOT NULL,
    distance REAL NOT NULL CHECK (distance >= 0),
    UNIQUE (person, day)
);
CREATE INDEX IF NOT EXISTS attendance_day ON attendance (day);
"""


def init_app(app: Flask) -> None:
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    app.teardown_appcontext(lambda _: g.pop("db").close() if "db" in g else None)
    with app.app_context():
        get_db().executescript(SCHEMA)


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"], timeout=10)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")  # off by default, which would leave orphaned records
    return g.db


def set_admin(username: str, password: str) -> None:
    if not username.strip() or len(password) < 10:
        raise ValueError("Use a username and a password of at least 10 characters.")
    with get_db() as db:
        db.execute("INSERT OR REPLACE INTO admins VALUES (?, ?)", (username, generate_password_hash(password)))


def has_admin() -> bool:
    return get_db().execute("SELECT 1 FROM admins").fetchone() is not None


# Checked when the username is unknown, so both failures take the same time.
_DUMMY_HASH = generate_password_hash("no such user")


def check_admin(username: str, password: str) -> bool:
    row = get_db().execute("SELECT password_hash FROM admins WHERE username = ?", (username,)).fetchone()
    return check_password_hash(row["password_hash"] if row else _DUMMY_HASH, password) and row is not None


def add_person(person_id: str, name: str, embedding: bytes) -> int:
    with get_db() as db:
        cursor = db.execute(
            "INSERT INTO people (person_id, name, embedding, consented_at) VALUES (?, ?, ?, ?)",
            (person_id, name, embedding, now()),
        )
    return cursor.lastrowid


def list_people() -> list[sqlite3.Row]:
    return get_db().execute("SELECT * FROM people ORDER BY name COLLATE NOCASE").fetchall()


def delete_person(row_id: int) -> bool:
    with get_db() as db:
        return db.execute("DELETE FROM people WHERE id = ?", (row_id,)).rowcount > 0


def mark_attendance(person: int, distance: float) -> bool:
    """One row per person per day. The database enforces it, so repeated frames can't add another."""
    timestamp = now()
    with get_db() as db:
        cursor = db.execute(
            "INSERT INTO attendance (person, day, time, distance) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (person, timestamp[:10], timestamp, distance),
        )
    return cursor.rowcount > 0


def search_attendance(text: str = "", start: str = "", end: str = "", limit: int = -1) -> list[sqlite3.Row]:
    pattern = "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    return (
        get_db()
        .execute(
            r"""SELECT p.name, p.person_id, a.day, a.time, a.distance
            FROM attendance a JOIN people p ON p.id = a.person
            WHERE (p.name LIKE :text ESCAPE '\' OR p.person_id LIKE :text ESCAPE '\')
              AND (:start = '' OR a.day >= :start) AND (:end = '' OR a.day <= :end)
            ORDER BY a.time DESC LIMIT :limit""",
            {"text": pattern, "start": start, "end": end, "limit": limit},
        )
        .fetchall()
    )


def daily_counts(days: int = 14) -> list[sqlite3.Row]:
    rows = get_db().execute("SELECT day, COUNT(*) AS n FROM attendance GROUP BY day ORDER BY day DESC LIMIT ?", (days,))
    return rows.fetchall()[::-1]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")
