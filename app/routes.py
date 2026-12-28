import csv
import io
import time
from datetime import date
from functools import wraps

from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from app import database, people

bp = Blueprint("main", __name__)
_failures: dict[str, list[float]] = {}
MAX_FAILURES, LOCK_SECONDS = 5, 300


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "admin" not in session:
            return redirect(url_for("main.login"))
        return view(*args, **kwargs)

    return wrapped


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        address = request.remote_addr or ""
        recent = [t for t in _failures.get(address, []) if time.monotonic() - t < LOCK_SECONDS]
        if len(recent) >= MAX_FAILURES:
            flash("Too many attempts. Try again in a few minutes.", "error")
            return render_template("login.html", ready=True), 429
        if database.check_admin(request.form.get("username", ""), request.form.get("password", "")):
            _failures.pop(address, None)
            session.clear()
            session["admin"] = request.form["username"]
            return redirect(url_for("main.index"))
        _failures[address] = [*recent, time.monotonic()]
        flash("Wrong username or password.", "error")
    return render_template("login.html", ready=database.has_admin())


@bp.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("main.login"))


@bp.get("/health")
def health():
    database.get_db().execute("SELECT 1")
    return {"status": "ok"}


@bp.get("/")
@login_required
def index():
    today = date.today().isoformat()
    counts = database.daily_counts()
    return render_template(
        "index.html",
        people=database.list_people(),
        present=len(database.search_attendance(start=today, end=today)),
        records=database.search_attendance(limit=8),
        counts=counts,
        highest=max((row["n"] for row in counts), default=1),
    )


@bp.route("/register", methods=["GET", "POST"])
@login_required
def register():
    if request.method == "POST":
        photo = request.files.get("photo")
        try:
            people.register(
                request.form.get("name", ""),
                request.form.get("person_id", ""),
                photo.read() if photo else b"",
                request.form.get("consent") == "yes",
            )
        except ValueError as error:
            flash(str(error), "error")
            return render_template("register.html", form=request.form), 400
        flash(f"{request.form['name'].strip()} is registered. The photo was not kept.", "success")
        return redirect(url_for("main.index"))
    return render_template("register.html", form={})


@bp.post("/people/<int:row_id>/delete")
@login_required
def delete_person(row_id: int):
    if not database.delete_person(row_id):
        abort(404)
    flash("The person, their face data and their attendance were deleted.", "success")
    return redirect(url_for("main.index"))


@bp.get("/camera")
@login_required
def camera():
    return render_template("camera.html", camera=current_app.extensions["camera"])


@bp.post("/camera/<any(start, stop):action>")
@login_required
def control_camera(action: str):
    worker = current_app.extensions["camera"]
    try:
        worker.start() if action == "start" else worker.stop()
    except RuntimeError as error:
        flash(str(error), "error")
    return redirect(url_for("main.camera"))


@bp.get("/video-feed")
@login_required
def video_feed():
    worker = current_app.extensions["camera"]
    if not worker.running:
        abort(409)
    return Response(worker.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


def filters() -> dict[str, str]:
    values = {key: request.args.get(key, "").strip() for key in ("text", "start", "end")}
    for key in ("start", "end"):
        try:
            values[key] = date.fromisoformat(values[key]).isoformat() if values[key] else ""
        except ValueError:
            abort(400, "Dates must look like 2026-01-31.")
    return values


@bp.get("/attendance")
@login_required
def attendance():
    values = filters()
    return render_template("attendance.html", records=database.search_attendance(**values), filters=values)


@bp.get("/attendance/export")
@login_required
def export_attendance():
    def safe(text: str) -> str:
        return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text  # spreadsheet formulas

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Name", "Person ID", "Date", "Time", "Match distance"])
    for row in database.search_attendance(**filters()):
        writer.writerow([safe(row["name"]), safe(row["person_id"]), row["day"], row["time"], f"{row['distance']:.3f}"])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=intelliface-attendance.csv"},
    )
