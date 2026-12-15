"""Train the close-up punch model from labelled recordings.

    python scripts/train_model.py ~/Desktop/train*.mp4

Every video needs its punches marked first with scripts/label_punches.py.
Each video is held out in turn and scored by a model trained on the others,
which is the honest estimate of how it'll do live; then a model trained on
all of them is saved to src/hushus/punch_model.npz.
"""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from sklearn.linear_model import LogisticRegression

from hushus.app import create_hand_landmarker
from hushus.closeup import BEFORE, MODEL, SIZE, ClosePunchDetector, Model

TOLERANCE = 3  # frames a detection may be off from a mark and still count
THRESHOLD = 0.7


class Recorder:
    """Stands in for the model to capture the detector's input for every frame."""

    def __init__(self):
        self.windows = []

    def probability(self, features):
        self.windows.append(features)
        return 0.0


def load(path):
    """The video's frames, shrunk, and the hand tracker's landmarks for each."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frames, hands = [], []
    with create_hand_landmarker() as landmarker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hands.append(landmarker.detect_for_video(image, int(len(frames) * 1000 / fps)).hand_landmarks)
            frames.append(cv2.resize(frame, SIZE))
    marks = json.loads(path.with_suffix(".punches.json").read_text())["punches"]
    return frames, hands, marks, fps


def replay(session, model, threshold=THRESHOLD):
    frames, hands, _, fps = session
    detector = ClosePunchDetector(threshold, model)
    found = []
    for index, (frame, seen) in enumerate(zip(frames, hands)):
        found += [round(punch.time * fps) for punch in detector.update(frame, index / fps, seen)]
    return found


def training_rows(session):
    recorder = Recorder()
    replay(session, recorder)
    marks = session[2]
    # The first window is complete once BEFORE + 1 + AFTER frames have moved
    # since frame 0, and it judges its middle frame.
    middles = range(BEFORE + 1, BEFORE + 1 + len(recorder.windows))
    labels = [any(abs(middle - mark) <= 1 for mark in marks) for middle in middles]
    return np.array(recorder.windows), np.array(labels)


def fit(sessions):
    rows = [training_rows(session) for session in sessions]
    x = np.vstack([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    regression = LogisticRegression(alpha=10, class_weight="balanced", max_iter=5000).fit((x - mean) / scale, y)
    return Model(mean, scale, regression.coef_[0], float(regression.intercept_[0]))


def score(found, marks):
    """Caught, extra and missed punches, matching each detection to at most one mark."""
    unmatched = list(marks)
    caught = 0
    for frame in found:
        near = [mark for mark in unmatched if abs(mark - frame) <= TOLERANCE]
        if near:
            unmatched.remove(min(near, key=lambda mark: abs(mark - frame)))
            caught += 1
    return caught, len(found) - caught, len(unmatched)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()

    print("Tracking hands in each video...", flush=True)
    sessions = {path.name: load(path) for path in args.videos}
    if len(sessions) > 1:
        totals = np.zeros(3, int)
        for name, held_out in sessions.items():
            model = fit([s for n, s in sessions.items() if n != name])
            caught, extra, missed = score(replay(held_out, model), held_out[2])
            totals += (caught, extra, missed)
            print(f"{name}: caught {caught}/{caught + missed}, {extra} extra")
        caught, extra, missed = totals
        print(f"held out overall: caught {caught}/{caught + missed}, {extra} extra, F1 {2 * caught / (2 * caught + extra + missed):.2f}")

    model = fit(sessions.values())
    model.save()
    print(f"Saved {MODEL}.")


if __name__ == "__main__":
    main()
