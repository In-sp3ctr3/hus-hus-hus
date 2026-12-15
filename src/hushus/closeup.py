"""Close-up punch detection with a small model trained on labelled sessions.

When you sit close to the camera your elbows are out of frame and the pose
model loses your arms, but your fists are still in the picture. Each frame is
boiled down to where in the picture things moved and where the hand tracker
sees your hands, and a logistic regression trained on punches marked by hand
(see ``scripts/train_model.py``) looks at a few frames either side to decide
whether a punch went out.

It doesn't know which arm threw the punch, so ``Punch.arm`` is just the side
of the frame where most of the motion was.
"""

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from hushus.punches import Punch

# Frames are shrunk to this size first, which keeps this cheap and independent
# of the camera resolution.
SIZE = (160, 120)
# How much a pixel's brightness has to change between frames to count as moving.
PIXEL_CHANGE = 25
GRID = (4, 3)  # columns, rows of the motion grid
# Frames before and after the one being judged. AFTER is the delay in frames.
BEFORE, AFTER = 4, 2
WARMUP = 0.5  # seconds the camera takes to settle its exposure
MODEL = Path(__file__).with_name("punch_model.npz")


def gray(frame):
    return cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, SIZE), cv2.COLOR_BGR2GRAY), (5, 5), 0)


def frame_features(moving, hands):
    """One frame: how much moved overall and per grid cell, and where the hands are.

    ``hands`` is the hand tracker's landmarks, one list of points per hand.
    """
    height, width = moving.shape
    cells = [
        moving[row * height // GRID[1] : (row + 1) * height // GRID[1], col * width // GRID[0] : (col + 1) * width // GRID[0]].mean()
        for row in range(GRID[1])
        for col in range(GRID[0])
    ]
    boxes = sorted(_box(hand) for hand in hands)
    slots = []
    for right in (False, True):
        box = next((box for box in boxes if (box[0] >= 0.5) == right), None)
        slots += [1.0, *box] if box else [0.0] * 5
    return np.array([moving.mean(), *cells, len(hands), *slots], np.float32)


def _box(hand):
    xs, ys = [point.x for point in hand], [point.y for point in hand]
    return (float(np.mean(xs)), float(np.mean(ys)), max(xs) - min(xs), max(ys) - min(ys))


def window_features(window):
    """The model's input for the middle frame of ``BEFORE + 1 + AFTER`` frames' features."""
    window = np.asarray(window)
    return np.concatenate([window.ravel(), np.diff(window, axis=0).ravel()])


class Model:
    """Logistic regression weights saved by ``scripts/train_model.py``."""

    def __init__(self, mean, scale, coef, intercept):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, float(intercept)

    @classmethod
    def load(cls, path=MODEL):
        weights = np.load(path)
        return cls(weights["mean"], weights["scale"], weights["coef"], weights["intercept"])

    def save(self, path=MODEL):
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept)

    def probability(self, features):
        z = (features - self.mean) / self.scale @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))


class ClosePunchDetector:
    """Counts a punch when the model's confidence peaks above ``threshold``."""

    def __init__(self, threshold=0.7, model=None):
        self.threshold = threshold
        self.model = model or Model.load()
        self.probability = 0.0
        self._previous = None
        self._start = None
        self._frames = deque(maxlen=BEFORE + 1 + AFTER)  # (features, time, where)
        self._scored = deque(maxlen=3)  # (probability, time, where) of the last judged frames

    def update(self, frame, now, hands):
        """Feed one frame and the hand tracker's landmarks for it.

        Returns the punch, if any, from ``AFTER + 1`` frames ago.
        """
        current = gray(frame)
        previous, self._previous = self._previous, current
        if previous is None:
            self._start = now
            return []
        moving = cv2.absdiff(current, previous) > PIXEL_CHANGE
        ys, xs = np.nonzero(moving)
        where = (xs.mean() / SIZE[0], ys.mean() / SIZE[1]) if len(xs) else (0.5, 0.5)
        self._frames.append((frame_features(moving, hands), now, where))
        if len(self._frames) < self._frames.maxlen:
            return []

        _, middle_time, middle_where = self._frames[BEFORE]
        self.probability = float(self.model.probability(window_features([f for f, _, _ in self._frames])))
        self._scored.append((self.probability, middle_time, middle_where))
        if len(self._scored) < 3:
            return []
        (before, _, _), (peak, time, (x, y)), (after, _, _) = self._scored
        if peak >= self.threshold and before <= peak > after and time - self._start >= WARMUP:
            return [Punch("left" if x < 0.5 else "right", time, (x, y))]
        return []

    def readout(self):
        return [f"punch: {self.probability:.2f} (needs {self.threshold:.2f})"]
