import numpy as np

from hushus.closeup import AFTER, BEFORE, ClosePunchDetector, Model

FPS = 30
BLANK = np.zeros((120, 160, 3), np.uint8)


class Scripted:
    """A stand-in model that answers with a fixed list of probabilities."""

    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)

    def probability(self, features):
        return next(self.probabilities, 0.0)


def run(probabilities, warmed_up=True):
    """Frame indexes into ``probabilities`` where punches were counted."""
    lead = [0.0] * (FPS if warmed_up else 0)  # a second of nothing, past the camera warm-up
    detector = ClosePunchDetector(threshold=0.7, model=Scripted(lead + probabilities))
    # The first frame has nothing to compare with, and the first judged frame
    # is the middle of the first full window.
    first_judged = 1 + BEFORE
    found = []
    for index in range(first_judged + AFTER + len(lead) + len(probabilities) + 2):
        found += [round(p.time * FPS) - first_judged - len(lead) for p in detector.update(BLANK, index / FPS, [])]
    return found


def test_peak_above_threshold_counts_once():
    assert run([0.1, 0.5, 0.9, 0.6, 0.2]) == [2]


def test_below_threshold_does_not_count():
    assert run([0.1, 0.6, 0.65, 0.6, 0.1]) == []


def test_combo_punches_two_frames_apart_both_count():
    assert run([0.1, 0.9, 0.2, 0.9, 0.2]) == [1, 3]


def test_nothing_counts_while_the_camera_warms_up():
    assert run([0.1, 0.9, 0.1], warmed_up=False) == []


def test_shipped_model_ignores_a_still_picture():
    detector = ClosePunchDetector(model=Model.load())
    assert not any(detector.update(BLANK, index / FPS, []) for index in range(60))
