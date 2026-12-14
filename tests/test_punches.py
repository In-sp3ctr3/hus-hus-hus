import math
from collections import namedtuple

from hushus.punches import ARMS, ComboCounter, Punch, PunchDetector, extension

Point = namedtuple("Point", "x y z visibility", defaults=(1.0,))

ARM_SEGMENT = 0.3


def arm(reach, side=1):
    """Shoulder, elbow, wrist for an arm with the given extension."""
    span = 2 * ARM_SEGMENT * reach
    bend = math.sqrt(ARM_SEGMENT**2 - (span / 2) ** 2)
    return Point(0, 0, 0), Point(side * span / 2, bend, 0), Point(side * span, 0, 0)


def pose(left=0.5, right=0.5, visibility=1.0):
    landmarks = [Point(0, 0, 0, visibility) for _ in range(33)]
    for name, reach, side in (("left", left, 1), ("right", right, -1)):
        for index, point in zip(ARMS[name], arm(reach, side)):
            landmarks[index] = point._replace(visibility=visibility)
    return landmarks


def run(detector, frames):
    punches = []
    for now, kwargs in frames:
        punches += detector.update(pose(**kwargs), now)
    return punches


def test_extension_of_straight_and_bent_arm():
    assert math.isclose(extension(*arm(1.0)), 1.0)
    assert math.isclose(extension(*arm(0.5)), 0.5)


def test_fast_extension_is_a_punch():
    punches = run(PunchDetector(), [(0.0, {}), (0.1, {"right": 0.75}), (0.2, {"right": 0.95})])
    assert [p.arm for p in punches] == ["right"]


def test_slow_extension_is_not_a_punch():
    frames = [(0.0, {}), (0.3, {"left": 0.7}), (0.6, {"left": 0.8}), (0.9, {"left": 0.95})]
    assert run(PunchDetector(), frames) == []


def test_holding_the_arm_out_counts_once():
    frames = [(0.0, {}), (0.1, {"left": 0.95}), (0.2, {"left": 0.97}), (0.3, {"left": 0.96})]
    assert len(run(PunchDetector(), frames)) == 1


def test_arm_must_return_to_guard_before_the_next_punch():
    frames = [
        (0.0, {}),
        (0.1, {"left": 0.95}),
        (0.2, {"left": 0.75}),
        (0.3, {"left": 0.95}),
        (0.4, {"left": 0.5}),
        (0.5, {"left": 0.95}),
    ]
    assert [p.time for p in run(PunchDetector(), frames)] == [0.1, 0.5]


def test_untracked_arm_is_ignored():
    frames = [(0.0, {}), (0.1, {"right": 0.95, "visibility": 0.2})]
    assert run(PunchDetector(), frames) == []


def test_combo_counts_quick_punches_and_resets_after_a_pause():
    combo = ComboCounter(gap=1.0)
    counts = [combo.add(Punch("left", t)) for t in (0.0, 0.4, 0.9, 2.5)]
    assert counts == [1, 2, 3, 1]
    assert combo.active(3.0)
    assert not combo.active(3.6)
