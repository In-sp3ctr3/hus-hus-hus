import numpy as np

from hushus.motion import MotionPunchDetector

BLANK = np.zeros((480, 640, 3), np.uint8)


def fist(left, size=300):
    """A frame with a bright block where a fist would fill the view."""
    frame = BLANK.copy()
    x = 0 if left else 640 - size
    frame[90 : 90 + size, x : x + size] = 255
    return frame


def run(detector, frames, fps=30):
    """Feeds the frames after a second of stillness, so warm-up is over."""
    punches = []
    for index, frame in enumerate([BLANK] * fps + frames):
        punches += detector.update(frame, index / fps)
    return punches


def test_burst_of_motion_is_a_punch_on_its_side():
    punches = run(MotionPunchDetector(), [BLANK, BLANK, fist(left=True), BLANK, BLANK])
    assert [p.arm for p in punches] == ["left"]
    assert punches[0].where[0] < 0.5


def test_still_frames_are_not_punches():
    assert run(MotionPunchDetector(), [BLANK] * 10) == []


def test_small_motion_is_ignored():
    assert run(MotionPunchDetector(), [BLANK, BLANK, fist(left=False, size=40), BLANK, BLANK]) == []


def test_punch_and_pull_back_count_once():
    frames = [BLANK, BLANK, fist(left=False), fist(left=False), BLANK, BLANK]
    assert len(run(MotionPunchDetector(), frames)) == 1


def test_punches_further_apart_than_min_gap_both_count():
    frames = [BLANK, BLANK, fist(left=True), BLANK] + [BLANK] * 10 + [fist(left=False), BLANK, BLANK]
    assert [p.arm for p in run(MotionPunchDetector(), frames)] == ["left", "right"]


def test_camera_warming_up_is_not_a_punch():
    detector = MotionPunchDetector()
    frames = [BLANK, fist(left=True), BLANK, BLANK]
    assert [p for index, frame in enumerate(frames) for p in detector.update(frame, index / 30)] == []
