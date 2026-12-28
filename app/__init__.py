import logging
import os
import secrets
from pathlib import Path

import click
from cryptography.fernet import Fernet
from flask import Flask
from flask_wtf import CSRFProtect

from app import database
from app.camera import AttendanceCamera
from app.recognition import FaceEngine

ROOT = Path(__file__).resolve().parent.parent


def local_secret(path: Path, make) -> str:
    """Read a secret from the instance folder, creating it on first run, readable by the owner only."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            file.write(make())
    return path.read_text().strip()


def create_app(config: dict | None = None, engine=None) -> Flask:
    app = Flask(__name__)
    instance = Path(os.getenv("INTELLIFACE_DATA", ROOT / "instance"))
    app.config.update(
        DATABASE=instance / "intelliface.sqlite3",
        CAMERA_SOURCE=os.getenv("CAMERA_SOURCE", "0"),
        MATCH_DISTANCE=float(os.getenv("MATCH_DISTANCE", "0.5")),
        CONFIRM_FRAMES=int(os.getenv("CONFIRM_FRAMES", "3")),
        MAX_CONTENT_LENGTH=8 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE", "0") == "1",
    )
    app.config.update(config or {})
    app.config.setdefault("SECRET_KEY", None)
    if not app.config["SECRET_KEY"]:
        app.config["SECRET_KEY"] = os.getenv("SECRET_KEY") or local_secret(
            instance / "session.key", lambda: secrets.token_hex(32)
        )
    key = app.config.get("EMBEDDING_KEY") or os.getenv("EMBEDDING_KEY")
    key = key or local_secret(instance / "embedding.key", lambda: Fernet.generate_key().decode())

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    CSRFProtect(app)
    database.init_app(app)
    app.extensions["cipher"] = Fernet(key)
    app.extensions["engine"] = engine or FaceEngine(os.getenv("YOLO_MODEL", "yolov8n.pt"))
    app.extensions["camera"] = AttendanceCamera(app)

    from app.routes import bp

    app.register_blueprint(bp)

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:"
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.cli.command("create-admin")
    @click.argument("username")
    @click.password_option()
    def create_admin(username: str, password: str) -> None:
        """Create an administrator, or change an existing one's password."""
        try:
            database.set_admin(username, password)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"Administrator {username} is ready.")

    return app
