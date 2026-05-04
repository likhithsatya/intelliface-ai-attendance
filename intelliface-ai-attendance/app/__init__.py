from pathlib import Path
import os

from flask import Flask

from app.database import init_db
from app.routes import bp


def create_app() -> Flask:
    """Application factory used by Flask and tests."""
    app = Flask(__name__)

    root_dir = Path(__file__).resolve().parent.parent
    database_path = Path(os.getenv("DATABASE", root_dir / "instance" / "intelliface.sqlite3"))
    upload_folder = Path(os.getenv("UPLOAD_FOLDER", root_dir / "app" / "static" / "uploads"))

    app.config.update(
        SECRET_KEY=os.getenv("SECRET_KEY", "change-this-in-production"),
        DATABASE=database_path,
        UPLOAD_FOLDER=upload_folder,
        MAX_CONTENT_LENGTH=8 * 1024 * 1024,
    )

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)

    init_db(app)
    app.register_blueprint(bp)
    return app
