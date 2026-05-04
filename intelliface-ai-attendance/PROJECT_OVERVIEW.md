# Project Overview

## Goal

IntelliFace demonstrates a complete AI attendance workflow: register people, detect them through a webcam, recognize known faces, store attendance, and export records.

## Core Modules

- `app/database.py` manages SQLite tables and duplicate-safe attendance inserts.
- `app/services/recognition.py` runs YOLOv8 detection and face embedding comparison.
- `app/services/camera.py` reads webcam frames and streams annotated JPEG output.
- `app/routes.py` exposes the Flask dashboard, camera controls, and CSV export.
- `app/templates/` contains the dashboard screens.

## Demo Data

The repository intentionally does not include real face images, attendance exports, model weights, or generated databases.

## Recommended GitHub Topics

`python`, `flask`, `opencv`, `yolov8`, `face-recognition`, `sqlite`, `attendance-system`, `computer-vision`, `ai-ml`
