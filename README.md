# IntelliFace: Real-Time Face Recognition Attendance

A Python and Flask web app that recognizes registered people from a live webcam and records their attendance automatically.

**Stack:** Python, YOLOv8 (Ultralytics), OpenCV, face_recognition, Flask, SQLite

## Features

- Live webcam attendance with annotated video in the browser
- YOLOv8 person detection, with support for an optional YOLOv8 face model
- Identity matching with face embeddings
- Registration with name, ID and a face photo
- One timestamped record per person per day, with duplicates blocked
- Dashboard for registration, live camera and records, with CSV export

## How it works

```text
Webcam (OpenCV) -> YOLOv8 detection -> face embeddings -> match against registered users -> SQLite record
```

1. A user registers with a clear face photo, which is stored as an embedding.
2. OpenCV reads webcam frames and YOLOv8 detects people.
3. Faces are encoded and compared with registered embeddings (distance tolerance 0.5).
4. A match is saved with a timestamp, once per person per day.

## Run it locally

Python 3.10 or 3.11 is recommended. The app is in the inner `intelliface-ai-attendance` folder.

```bash
git clone https://github.com/likhithsatya/intelliface-ai-attendance.git
cd intelliface-ai-attendance/intelliface-ai-attendance

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run.py
```

Then open http://127.0.0.1:5000. On macOS, run `brew install cmake` first if `face-recognition` fails to install. The YOLOv8 weights download on first use.

## Code guide

| File | Purpose |
| --- | --- |
| [`app/services/recognition.py`](intelliface-ai-attendance/app/services/recognition.py) | YOLOv8 detection and face matching |
| [`app/services/camera.py`](intelliface-ai-attendance/app/services/camera.py) | Webcam capture and video streaming |
| [`app/routes.py`](intelliface-ai-attendance/app/routes.py) | Dashboard, camera controls and CSV export |
| [`app/database.py`](intelliface-ai-attendance/app/database.py) | SQLite tables and duplicate-safe records |

See the [project overview](intelliface-ai-attendance/PROJECT_OVERVIEW.md) and the [detailed README](intelliface-ai-attendance/README.md) for more.

## Limitations and privacy

This is a local demo. It has no login system, and it stores face embeddings and photos. Before using it with real people, get their consent, add authentication, protect the stored data and set `SECRET_KEY`.

## License

MIT. See [LICENSE](intelliface-ai-attendance/LICENSE).
