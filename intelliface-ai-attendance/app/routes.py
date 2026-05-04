from __future__ import annotations

import csv
import io
import os
import sqlite3
from pathlib import Path
from uuid import uuid4

from flask import Blueprint, Response, current_app, flash, redirect, render_template, request, stream_with_context, url_for
from werkzeug.utils import secure_filename

from app.database import create_user, get_all_users, get_attendance_records, mark_attendance
from app.services.camera import AttendanceCamera
from app.services.recognition import FaceRecognitionService


bp = Blueprint("main", __name__)
recognition_service = FaceRecognitionService(
    person_model_path=os.getenv("YOLO_PERSON_MODEL", "yolov8n.pt"),
    # Put a YOLOv8 face model path here, for example "data/yolov8n-face.pt".
    # When omitted, YOLO detects people and face_recognition locates faces for embeddings.
    face_model_path=os.getenv("YOLO_FACE_MODEL") or None,
)
attendance_camera = AttendanceCamera(recognition_service)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@bp.route("/")
def index():
    users = get_all_users()
    records = get_attendance_records()[:8]
    return render_template("index.html", users=users, records=records, recognition=recognition_service)


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        person_id = request.form.get("person_id", "").strip()
        image = request.files.get("image")

        if not name or not person_id or image is None or not image.filename:
            flash("Name, ID, and face image are required.", "error")
            return redirect(url_for("main.register"))

        extension = Path(image.filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            flash("Upload a JPG, PNG, JPEG, or WEBP image.", "error")
            return redirect(url_for("main.register"))

        filename = f"{secure_filename(person_id)}-{uuid4().hex}{extension}"
        upload_path = Path(current_app.config["UPLOAD_FOLDER"]) / filename
        image.save(upload_path)

        try:
            encoding = recognition_service.encode_image(upload_path)
            create_user(person_id=person_id, name=name, image_path=f"uploads/{filename}", face_encoding=encoding)
        except (RuntimeError, ValueError, sqlite3.IntegrityError) as exc:
            upload_path.unlink(missing_ok=True)
            flash(str(exc), "error")
            return redirect(url_for("main.register"))

        flash(f"{name} registered successfully.", "success")
        return redirect(url_for("main.index"))

    return render_template("register.html")


@bp.route("/camera")
def camera():
    return render_template("camera.html", running=attendance_camera.running, recognition=recognition_service)


@bp.route("/camera/start", methods=["POST"])
def start_camera():
    try:
        camera_index = int(request.form.get("camera_index", 0))
        attendance_camera.start(camera_index=camera_index)
        flash("Attendance camera started.", "success")
    except (RuntimeError, ValueError) as exc:
        flash(str(exc), "error")
    return redirect(url_for("main.camera"))


@bp.route("/camera/stop", methods=["POST"])
def stop_camera():
    attendance_camera.stop()
    flash("Attendance camera stopped.", "success")
    return redirect(url_for("main.camera"))


@bp.route("/video-feed")
def video_feed():
    if not attendance_camera.running:
        return Response("Camera is not running.", status=409)

    def known_faces_provider():
        return recognition_service.load_known_faces(get_all_users())

    def on_match(match):
        mark_attendance(match.user_id)

    return Response(
        stream_with_context(attendance_camera.frames(known_faces_provider, on_match)),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@bp.route("/attendance")
def attendance():
    return render_template("attendance.html", records=get_attendance_records())


@bp.route("/attendance/export")
def export_attendance():
    records = get_attendance_records()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Name", "Person ID", "Date", "Timestamp", "Status"])
    for record in records:
        writer.writerow([record["name"], record["person_id"], record["attendance_date"], record["timestamp"], record["status"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=intelliface-attendance.csv"},
    )
