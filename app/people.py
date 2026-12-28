"""Registered people and their encrypted face embeddings. Photos are never stored."""

import sqlite3

import cv2
import numpy as np
from cryptography.fernet import InvalidToken
from flask import current_app

from app import database
from app.recognition import match


def known_faces() -> tuple[list[sqlite3.Row], np.ndarray]:
    rows = database.list_people()
    cipher = current_app.extensions["cipher"]
    try:
        faces = [np.frombuffer(cipher.decrypt(row["embedding"]), dtype=np.float64) for row in rows]
    except InvalidToken as error:
        raise RuntimeError(
            "Stored faces can't be decrypted. EMBEDDING_KEY has changed or the data is damaged."
        ) from error
    return rows, np.array(faces).reshape(len(rows), 128)


def register(name: str, person_id: str, photo: bytes, consent: bool) -> None:
    name, person_id = name.strip(), person_id.strip()
    if not consent:
        raise ValueError("The person has to agree to face recognition before you register them.")
    if not 1 <= len(name) <= 100 or not 1 <= len(person_id) <= 40:
        raise ValueError("Enter a name of up to 100 characters and an ID of up to 40.")
    frame = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR) if photo else None
    if frame is None:
        raise ValueError("That file isn't a picture. Use a JPG, PNG or WebP photo.")

    embedding = current_app.extensions["engine"].embed_registration(frame)
    rows, known = known_faces()
    existing = match(embedding, known, current_app.config["MATCH_DISTANCE"])
    if existing.index is not None:
        raise ValueError(f"This face is already registered as {rows[existing.index]['name']}.")
    token = current_app.extensions["cipher"].encrypt(np.asarray(embedding, dtype=np.float64).tobytes())
    try:
        database.add_person(person_id, name, token)
    except sqlite3.IntegrityError as error:
        raise ValueError(f"The ID {person_id} is already in use.") from error
