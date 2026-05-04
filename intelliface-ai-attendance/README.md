# IntelliFace AI Attendance System

IntelliFace is a Python Flask attendance system that combines YOLOv8 detection, OpenCV webcam streaming, face embeddings, and SQLite records. It is designed as a clean reference project for AI/ML full-stack demos, student submissions, and portfolio work.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Flask](https://img.shields.io/badge/Flask-3.x-000000)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-4D7CFE)
![SQLite](https://img.shields.io/badge/SQLite-Storage-003B57)

## Highlights

- Live webcam attendance flow using OpenCV
- Required YOLOv8 person detection with `ultralytics`
- Optional YOLOv8 face-box model support
- Identity matching with `face_recognition` embeddings
- Student or employee registration with name, ID, image path, and face encoding
- Automatic timestamped attendance marking
- Duplicate prevention for the same person on the same day
- Flask dashboard pages for registration, live camera, records, and CSV export
- SQLite database with simple, readable schema

## Screenshots

Add screenshots to `docs/screenshots/` after running the app locally.

| Dashboard | Register User |
| --- | --- |
| `docs/screenshots/dashboard.png` | `docs/screenshots/register.png` |

| Live Camera | Attendance Records |
| --- | --- |
| `docs/screenshots/camera.png` | `docs/screenshots/records.png` |

Suggested capture flow:

1. Start the app.
2. Visit `http://127.0.0.1:5000`.
3. Capture the dashboard, register, camera, and records pages.
4. Save images using the filenames above.
5. Replace the table paths with Markdown image tags when screenshots are ready.

## Demo Instructions

Use this flow for a live demo or recorded walkthrough:

1. Open the dashboard and show the model capability status.
2. Register a test user with a clear face image.
3. Start the attendance camera.
4. Stand in front of the webcam until the known face label appears.
5. Open attendance records and confirm the timestamp.
6. Refresh or scan again to show that duplicate attendance for the same date is prevented.
7. Export attendance as CSV.

## Tech Stack

- **Backend:** Flask
- **Computer vision:** OpenCV
- **Detection:** YOLOv8 through Ultralytics
- **Recognition:** `face_recognition` face embeddings
- **Database:** SQLite
- **Frontend:** Jinja templates, HTML, CSS

## Repository Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── database.py
│   ├── routes.py
│   ├── services/
│   │   ├── camera.py
│   │   └── recognition.py
│   ├── static/
│   │   ├── css/styles.css
│   │   └── uploads/
│   └── templates/
│       ├── attendance.html
│       ├── base.html
│       ├── camera.html
│       ├── index.html
│       └── register.html
├── data/
│   └── .gitkeep
├── docs/
│   └── screenshots/
├── instance/
│   └── .gitkeep
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── run.py
```

## Installation

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/your-username/intelliface-ai-attendance.git
cd intelliface-ai-attendance

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

On macOS, `face-recognition` may need CMake first:

```bash
brew install cmake
pip install -r requirements.txt
```

On Linux, you may need OpenCV and dlib build dependencies:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake python3-dev
```

## Configuration

Copy the example environment file if you want to customize paths:

```bash
cp .env.example .env
```

By default, the code loads `yolov8n.pt` for YOLOv8 person detection. Ultralytics can download this model automatically when internet access is available.

For YOLO-based face-box detection, place a compatible model at:

```text
data/yolov8n-face.pt
```

Then update [app/routes.py](app/routes.py):

```python
recognition_service = FaceRecognitionService(
    person_model_path="yolov8n.pt",
    face_model_path="data/yolov8n-face.pt",
)
```

Identity matching is still handled by face embeddings. YOLO detects people or face boxes; embeddings decide whether the face belongs to a registered person.

## Run Locally

```bash
python run.py
```

Open:

```text
http://127.0.0.1:5000
```

## Dashboard Pages

- `/` - Dashboard overview
- `/register` - Register student or employee
- `/camera` - Start or stop attendance camera
- `/attendance` - View attendance records
- `/attendance/export` - Export attendance as CSV

## How Attendance Works

1. A user registers with name, ID, and a clear face image.
2. The image is converted into a face embedding and stored in SQLite.
3. The webcam stream is read with OpenCV.
4. YOLOv8 detects people in the frame.
5. Face locations are encoded and compared against registered embeddings.
6. Known faces are marked present with a timestamp.
7. SQLite prevents duplicate entries for the same user on the same date.

## Privacy And Safety

This project stores biometric face embeddings and uploaded images. Before using it with real students or employees:

- Get clear consent.
- Add authentication and role-based access.
- Encrypt or protect the database and uploads.
- Define retention and deletion rules.
- Follow your local privacy laws and organization policies.

## Production Notes

- Change `SECRET_KEY` before deploying.
- Use Gunicorn or another WSGI server instead of Flask debug mode.
- Add login protection before exposing the dashboard.
- Store uploaded images and the SQLite database on durable storage.
- Consider PostgreSQL for multi-user deployments.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
