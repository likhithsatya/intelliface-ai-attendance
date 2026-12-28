# IntelliFace

Attendance by face recognition. People register once, then a webcam marks them present as they walk past.

**Stack:** Python, YOLOv8 (Ultralytics), OpenCV, dlib face embeddings, Flask, SQLite

![A registered person recognized and a stranger left unknown](docs/camera.png)

## What it does

- Finds people with YOLOv8, then finds and recognizes their faces
- Leaves anyone who isn't a close enough match as Unknown
- Marks a person only after several matching frames in a row, and only once a day
- Registers people from one photo, with recorded consent. It refuses photos with no face or several faces, a face that is already registered, and an ID already in use
- Shows a dashboard, a live view, and records you can search by name, ID and date and export to CSV
- Requires an administrator login for every page
- Deletes a person's face data and records together

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[YOLOv8<br/>finds people]
    B --> C[HOG<br/>finds the face]
    C --> D[dlib<br/>128-number embedding]
    D --> E{Nearest registered<br/>face within 0.5?}
    E -- no --> F[Unknown]
    E -- yes, 3 frames in a row --> G[(SQLite<br/>one row per day)]
```

Detection and recognition are separate steps in [`app/recognition.py`](app/recognition.py). Detection asks where the faces are. Recognition asks whose they are.

| File | Purpose |
| --- | --- |
| [`app/recognition.py`](app/recognition.py) | Face detection, embeddings and matching |
| [`app/camera.py`](app/camera.py) | One background worker that reads the camera and marks attendance |
| [`app/people.py`](app/people.py) | Registration checks and encrypted storage |
| [`app/database.py`](app/database.py) | Tables, constraints and queries |
| [`app/routes.py`](app/routes.py) | Pages, login and CSV export |

## Run it

Python 3.12 is what the tests use. No compiler or CMake is needed.

```bash
git clone https://github.com/likhithsatya/intelliface-ai-attendance.git
cd intelliface-ai-attendance
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
flask --app app create-admin yourname
python run.py
```

Open http://127.0.0.1:5000. The YOLOv8 weights (6 MB) download when the camera first starts. No webcam? Set `CAMERA_SOURCE` to a video file. Other settings are in [.env.example](.env.example).

## Measured results

`python -m eval.recognition path/to/people` registers half of the people with one photo each, then looks up every other photo. This is the result on the [AT&T Database of Faces](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html): 40 people, 400 photos, with 179 lookups of registered people and 200 of strangers.

| Distance limit | Right name | Wrong name | Left unknown | Strangers accepted |
| --- | --- | --- | --- | --- |
| 0.40 | 83.8% | 0% | 16.2% | 0% |
| 0.45 | 95.5% | 0% | 4.5% | 0% |
| **0.50 (default)** | **100%** | **0%** | **0%** | **1.5%** |
| 0.55 | 100% | 0% | 0% | 6.0% |
| 0.60 | 100% | 0% | 0% | 27.5% |

A looser limit lets strangers in. A stricter one misses real people. Use 0.45 if a false entry is worse than a missed one.

These photos are clear, frontal and taken indoors, so expect lower scores from a real camera. This is **recognition accuracy**, not detection mAP. mAP measures how well boxes are placed, and it can't be compared with these numbers.

## Security and privacy

- Photos are never stored. Each becomes an embedding encrypted with Fernet (AES).
- Keys are generated on first run, outside the repository, readable only by their owner. Losing `embedding.key` makes stored faces unreadable, so back it up separately from the database.
- Passwords are hashed, repeated failed logins are blocked for five minutes, and forms carry CSRF tokens.
- CSV export neutralizes spreadsheet formulas in names.

Face data is regulated in many places. Get legal advice, a retention period and written consent before using this with real people.

## Tests

```bash
pip install -r requirements-dev.txt
pytest          # one test downloads the YOLOv8 weights; skip it with -m "not model"
ruff check .
```

## Limits

- **No liveness check.** A photo or phone screen held up to the camera can pass as the person. Don't use it for access control.
- The face detector needs a mostly frontal face. It misses people turned to the side.
- Face recognition models are known to be less accurate for some groups of people. The test set here is small and not diverse, so measure on your own population.
- One camera, one server process and SQLite.

## Next

- Liveness detection
- A detector that handles side views

## Credits

Demo faces: AT&T Laboratories Cambridge. Face models: [dlib](http://dlib.net) by Davis King. Code license: [MIT](LICENSE). Ultralytics YOLOv8 is licensed under AGPL-3.0, which matters if you reuse this commercially.
