"""Measure recognition on labelled photos, and show what each distance limit would do.

python -m eval.recognition path/to/people

The folder holds one sub-folder per person with at least three photos each. Half of the people are
registered with their first photo. Every other photo is then looked up. Photos of the other half
test whether strangers stay unknown.

This is recognition accuracy: "is the name right?". It is not detection mAP, which measures "is the
box in the right place?". The two numbers can't be compared.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.recognition import FaceEngine, match


def load(folder: Path, engine: FaceEngine) -> tuple[dict[str, list[np.ndarray]], int, int]:
    """Embeddings per person, the number of photos, and how many had no detectable face."""
    people, photos, missed = {}, 0, 0
    for person in sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)):
        for path in sorted(person.iterdir(), key=lambda p: (len(p.name), p.name)):
            image = cv2.imread(str(path))
            if image is None:
                continue
            photos += 1
            # Small archive photos need enlarging. A border gives the detector room around a tight crop.
            if max(image.shape[:2]) < 400:
                image = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            image = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
            faces = engine.faces_whole_frame(image)
            if faces:
                people.setdefault(person.name, []).append(engine.embed(image, faces[0]))
            else:
                missed += 1
    return people, photos, missed


def score(people: dict[str, list[np.ndarray]], limit: float) -> dict:
    names = list(people)
    registered, strangers = names[::2], names[1::2]
    known = np.array([people[name][0] for name in registered])
    correct = wrong = unknown = accepted = 0
    for i, name in enumerate(registered):
        for face in people[name][1:]:
            result = match(face, known, limit)
            correct += result.index == i
            unknown += result.index is None
            wrong += result.index not in (i, None)
    stranger_faces = [face for name in strangers for face in people[name]]
    for face in stranger_faces:
        accepted += match(face, known, limit).index is not None
    total = correct + wrong + unknown
    return {
        "limit": limit,
        "recognized": round(correct / total, 4),
        "wrong_name": round(wrong / total, 4),
        "left_unknown": round(unknown / total, 4),
        "strangers_accepted": round(accepted / len(stranger_faces), 4),
        "lookups": total,
        "stranger_lookups": len(stranger_faces),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    people, photos, missed = load(args.folder, FaceEngine())
    people = {name: faces for name, faces in people.items() if len(faces) >= 2}
    if len(people) < 2:
        parser.error("Need at least two people with two usable photos each.")
    print(f"{len(people)} people, {photos} photos, {missed} with no face found")
    for limit in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
        print(json.dumps(score(people, limit)))


if __name__ == "__main__":
    main()
