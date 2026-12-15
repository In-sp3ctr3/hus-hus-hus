"""Draws what the trackers see: pose and hand skeletons with their labels."""

import cv2
from mediapipe.tasks.python import vision

from hushus.punches import ARMS

# Just the arms: shoulder to elbow to wrist. The hand tracker covers the rest.
POSE_CONNECTIONS = [pair for shoulder, elbow, wrist in ARMS.values() for pair in ((shoulder, elbow), (elbow, wrist))]
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
ARM_JOINTS = {joint for joints in ARMS.values() for joint in joints}
FINGERTIPS = (4, 8, 12, 16, 20)
# Below this the pose model is guessing, usually about joints outside the frame.
MIN_VISIBILITY = 0.5

# BGR
BONE = (255, 230, 0)
HAND_BONE = (120, 255, 0)
JOINT = (255, 255, 255)
LABEL = (120, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_pixels(landmark, frame):
    height, width = frame.shape[:2]
    return int(landmark.x * width), int(landmark.y * height)


def draw_pose(frame, landmarks):
    points = {
        index: to_pixels(landmark, frame)
        for index, landmark in enumerate(landmarks)
        if index in ARM_JOINTS and landmark.visibility >= MIN_VISIBILITY and 0 <= landmark.x <= 1 and 0 <= landmark.y <= 1
    }
    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], BONE, 2, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(frame, point, 4, JOINT, -1, cv2.LINE_AA)


def draw_hand(frame, landmarks, label, score):
    points = [to_pixels(landmark, frame) for landmark in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], HAND_BONE, 2, cv2.LINE_AA)
    for index, point in enumerate(points):
        cv2.circle(frame, point, 3, JOINT, -1, cv2.LINE_AA)
        if index in FINGERTIPS:
            cv2.circle(frame, point, 7, HAND_BONE, 1, cv2.LINE_AA)

    xs, ys = zip(*points)
    left, top, right, bottom = min(xs) - 15, min(ys) - 15, max(xs) + 15, max(ys) + 15
    draw_brackets(frame, left, top, right, bottom, LABEL)
    cv2.putText(frame, f"{label.upper()} {score:.0%}", (left, top - 8), FONT, 0.5, LABEL, 1, cv2.LINE_AA)


def draw_brackets(frame, left, top, right, bottom, color, length=14):
    """Just the corners of a box, like a camera's focus frame."""
    for x, y, dx, dy in ((left, top, 1, 1), (right, top, -1, 1), (left, bottom, 1, -1), (right, bottom, -1, -1)):
        cv2.line(frame, (x, y), (x + dx * length, y), color, 2, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + dy * length), color, 2, cv2.LINE_AA)
