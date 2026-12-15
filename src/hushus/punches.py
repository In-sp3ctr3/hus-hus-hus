"""Punch detection from pose landmarks.

A punch is an arm going from bent to straight, fast. How straight an arm is
gets measured as its extension: the shoulder-to-wrist distance divided by the
length of the arm (upper arm + forearm). A locked-out arm is close to 1.0 and
a boxing guard sits around 0.5. Because it is a ratio, it doesn't matter how
far from the camera you stand.

This works on MediaPipe's 3D world landmarks, so a jab thrown straight at the
camera still reads as the arm extending, even though the wrist barely moves
on screen.
"""

from dataclasses import dataclass
import math

# MediaPipe Pose landmark indices for (shoulder, elbow, wrist).
ARMS = {"left": (11, 13, 15), "right": (12, 14, 16)}


@dataclass(frozen=True)
class Punch:
    arm: str
    time: float
    # Where on screen it happened, as fractions of the frame size, if the
    # detector knows. The app falls back to the wrist position otherwise.
    where: tuple | None = None


def extension(shoulder, elbow, wrist):
    arm_length = math.dist(_xyz(shoulder), _xyz(elbow)) + math.dist(_xyz(elbow), _xyz(wrist))
    if arm_length == 0:
        return 0.0
    return math.dist(_xyz(shoulder), _xyz(wrist)) / arm_length


def _xyz(point):
    return point.x, point.y, point.z


class PunchDetector:
    """Turns a stream of pose landmarks into punches.

    An arm has to come back to its guard (below ``guard``) before it can throw
    again, so holding an arm out counts once. A punch only counts if the arm
    gets from the guard to ``extended`` within ``max_duration`` seconds; slowly
    reaching out for something doesn't count.
    """

    def __init__(self, extended=0.85, guard=0.65, max_duration=0.35, min_visibility=0.5):
        self.extended = extended
        self.guard = guard
        self.max_duration = max_duration
        self.min_visibility = min_visibility
        self.extensions = dict.fromkeys(ARMS)
        self._left_guard_at = dict.fromkeys(ARMS)

    def update(self, landmarks, now):
        """Feed one frame of world landmarks; returns the punches it completed."""
        punches = []
        for arm, indices in ARMS.items():
            joints = [landmarks[i] for i in indices]
            if min(joint.visibility for joint in joints) < self.min_visibility:
                self.extensions[arm] = None
                self._left_guard_at[arm] = None
                continue

            reach = extension(*joints)
            self.extensions[arm] = reach
            if reach <= self.guard:
                self._left_guard_at[arm] = now
            elif reach >= self.extended and self._left_guard_at[arm] is not None:
                if now - self._left_guard_at[arm] <= self.max_duration:
                    punches.append(Punch(arm, now))
                self._left_guard_at[arm] = None
        return punches

    def readout(self):
        return [f"{arm}: {'-' if reach is None else f'{reach:.2f}'}" for arm, reach in self.extensions.items()]


class ComboCounter:
    """Counts punches thrown in quick succession: one, two, three."""

    def __init__(self, gap=1.0):
        self.gap = gap
        self.count = 0
        self._last = -math.inf

    def add(self, punch):
        self.count = self.count + 1 if self.active(punch.time) else 1
        self._last = punch.time
        return self.count

    def active(self, now):
        return now - self._last <= self.gap
