# Contributing

Thanks for improving IntelliFace.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

## Pull Request Checklist

- Keep changes focused and easy to review.
- Run `python -m compileall app run.py` before submitting.
- Do not commit generated databases, uploaded face images, model weights, or virtual environments.
- Update the README when behavior, setup, or dashboard routes change.

## Data Privacy

Do not commit real student or employee images, face embeddings, attendance exports, or private datasets.
