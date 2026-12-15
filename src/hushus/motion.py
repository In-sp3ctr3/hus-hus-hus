"""Close-up punch detection from raw frame motion.

When you sit close to the camera your elbows are out of frame and the pose
model loses your arms. Your fists are still in frame, though, and a punch is
the fastest, biggest thing that happens in the picture: for a frame or two a
large part of the image changes at once. This counts those bursts.

It doesn't know which arm threw the punch, so ``Punch.arm`` is just the side
of the frame where most of the motion was.

Pulling a fist back to guard is a burst of motion too. What gives it away is
the hand tracker: a real punch blurs the fist enough that the tracker loses
it for a frame or two, while on the way back into guard both hands stay
tracked. So when the app passes in how many hands it's tracking, a burst
during which both hands were tracked throughout doesn't count.
"""

import cv2
import numpy as np

from hushus.punches import Punch

# Frames are shrunk to this size first, which makes the threshold independent
# of the camera resolution and keeps this cheap.
SIZE = (160, 120)
# How much a pixel's brightness has to change between frames to count as moving.
PIXEL_CHANGE = 25
# Frames after a peak to wait for the hand tracker before deciding. A punch's
# blur often only shows up a frame or two after the motion peaks.
CONFIRM_FRAMES = 2


class MotionPunchDetector:
    """Counts a punch whenever the share of moving pixels peaks above ``threshold``.

    Bursts closer together than ``min_gap`` seconds are treated as one, so the
    punch and pulling the fist back don't count twice. Nothing counts for the
    first ``warmup`` seconds, while the camera is still adjusting its exposure
    and the whole picture changes brightness.
    """

    def __init__(self, threshold=0.03, min_gap=0.3, warmup=0.5):
        self.threshold = threshold
        self.min_gap = min_gap
        self.warmup = warmup
        self._start = None
        self.level = 0.0
        self._previous_frame = None
        self._previous_level = 0.0
        self._candidate = None  # (level, time, x, y) of the last frame
        self._last_punch = -np.inf
        self._previous_hands = None
        self._pending = []  # (punch, hands tracked in each frame since its peak)

    def update(self, frame, now, hands=None):
        """Feed one frame and, if known, how many hands the tracker sees in it."""
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, SIZE), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        previous, self._previous_frame = self._previous_frame, gray
        if previous is None:
            self._start = now
            self._previous_hands = hands
            return []

        moving = cv2.absdiff(gray, previous) > PIXEL_CHANGE
        level = float(moving.mean())
        ys, xs = np.nonzero(moving)
        x, y = (xs.mean() / SIZE[0], ys.mean() / SIZE[1]) if len(xs) else (0.5, 0.5)

        # The last frame was a peak if motion rose into it and fell after it.
        peaks = []
        candidate = self._candidate
        if (
            candidate is not None
            and candidate[0] >= self.threshold
            and self._previous_level <= candidate[0] >= level
            and candidate[1] - self._last_punch >= self.min_gap
            and candidate[1] - self._start >= self.warmup
        ):
            _, peak_time, peak_x, peak_y = candidate
            peaks.append(Punch("left" if peak_x < 0.5 else "right", peak_time, (peak_x, peak_y)))
            self._last_punch = peak_time

        self._previous_level = candidate[0] if candidate else 0.0
        self._candidate = (level, now, x, y)
        self.level = level
        punches = self._confirm(peaks, hands)
        self._previous_hands = hands
        return punches

    def _confirm(self, peaks, hands):
        if hands is None:
            return peaks
        for _, seen in self._pending:
            seen.append(hands)
        # The peak was the previous frame, so its hand count is the previous one.
        self._pending += [(peak, [self._previous_hands, hands]) for peak in peaks]
        ready = [(peak, seen) for peak, seen in self._pending if len(seen) > CONFIRM_FRAMES]
        self._pending = [(peak, seen) for peak, seen in self._pending if len(seen) <= CONFIRM_FRAMES]
        return [peak for peak, seen in ready if not all(count == 2 for count in seen)]

    def readout(self):
        return [f"motion: {self.level:.2f} (needs {self.threshold:.2f})"]
