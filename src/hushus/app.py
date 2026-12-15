"""Webcam loop: tracks your pose, spots punches, plays a HUS for each one."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from hushus.motion import MotionPunchDetector
from hushus.punches import ARMS, ComboCounter, PunchDetector
from hushus.sound import HusPlayer

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_PATH = Path.home() / ".cache" / "hushus" / "pose_landmarker_full.task"
WINDOW = "hus hus hus"
POPUP_SECONDS = 0.8
# BGR, cycled per punch so a combo doesn't read as one blob.
POPUP_COLORS = [(0, 215, 255), (90, 90, 255), (255, 170, 60)]
FONT = cv2.FONT_HERSHEY_DUPLEX
# Close-up mode effects.
TRAIL_FADE = 0.75  # share of the trail left after each frame
TRAIL_COLOR = np.array((255, 60, 220), np.float32) * 0.45  # BGR, hot pink, half strength
SHAKE_SECONDS = 0.15
SHAKE_PIXELS = 14


@dataclass
class Popup:
    x: int
    y: int
    born: float
    color: tuple


def model_path():
    if not MODEL_PATH.exists():
        print("Downloading the pose model (about 9 MB)...", flush=True)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        partial = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    return MODEL_PATH


def to_pixels(landmark, frame):
    height, width = frame.shape[:2]
    return int(landmark.x * width), int(landmark.y * height)


def draw_arms(frame, landmarks):
    for joints in ARMS.values():
        points = [to_pixels(landmarks[i], frame) for i in joints]
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 6, (255, 255, 255), -1, cv2.LINE_AA)


def draw_trail(frame, trail):
    """Adds a glow wherever something moved recently."""
    height, width = frame.shape[:2]
    glow = cv2.GaussianBlur(cv2.resize(trail, (width, height)), (0, 0), 5)
    frame[:] = np.clip(frame + glow[..., None] * TRAIL_COLOR, 0, 255).astype(np.uint8)


def shake(frame, popups, now, rng):
    """Jolts the picture for a moment after each punch."""
    fresh = [now - p.born for p in popups if now - p.born < SHAKE_SECONDS]
    if not fresh:
        return frame
    strength = SHAKE_PIXELS * (1 - min(fresh) / SHAKE_SECONDS)
    dx, dy = rng.uniform(-strength, strength, 2)
    shift = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, shift, frame.shape[1::-1], borderMode=cv2.BORDER_REFLECT)


def draw_popups(frame, popups, now):
    for popup in popups:
        age = (now - popup.born) / POPUP_SECONDS
        layer = frame.copy()
        # Shockwave ring that grows and thins out.
        radius = int(30 + 220 * age**0.5)
        cv2.circle(layer, (popup.x, popup.y), radius, popup.color, max(1, int(14 * (1 - age))), cv2.LINE_AA)
        origin = (popup.x - 60, popup.y - 40 - int(80 * age))
        cv2.putText(layer, "HUS", origin, FONT, 2.2, (0, 0, 0), 12, cv2.LINE_AA)
        cv2.putText(layer, "HUS", origin, FONT, 2.2, popup.color, 5, cv2.LINE_AA)
        cv2.addWeighted(layer, 1 - age, frame, age, 0, dst=frame)


def draw_hud(frame, total, combo, detector, now, debug):
    cv2.putText(frame, f"punches {total}", (20, 40), FONT, 1, (255, 255, 255), 2, cv2.LINE_AA)
    if combo.active(now) and combo.count > 1:
        cv2.putText(frame, f"{combo.count} combo", (20, 110), FONT, 2.2, (0, 0, 0), 10, cv2.LINE_AA)
        cv2.putText(frame, f"{combo.count} combo", (20, 110), FONT, 2.2, (0, 215, 255), 4, cv2.LINE_AA)
    if debug:
        for row, text in enumerate(detector.readout()):
            cv2.putText(frame, text, (20, frame.shape[0] - 20 - 30 * row), FONT, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def create_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path())),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.PoseLandmarker.create_from_options(options)


def punches_from_pose(landmarker, detector, frame, now):
    """Runs pose tracking on the frame, draws the arms and returns the punches."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(now * 1000))
    if not result.pose_landmarks:
        return []
    landmarks = result.pose_landmarks[0]
    draw_arms(frame, landmarks)
    return [
        replace(punch, where=(landmarks[ARMS[punch.arm][2]].x, landmarks[ARMS[punch.arm][2]].y))
        for punch in detector.update(result.pose_world_landmarks[0], now)
    ]


def run(args):
    source = int(args.source) if args.source.isdigit() else args.source
    from_camera = isinstance(source, int)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Couldn't open video source {args.source!r}.")
    # POS_MSEC is unreliable on some backends, and the landmarker rejects
    # timestamps that don't increase, so time files by frame count instead.
    file_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frame_index = 0

    if args.close_up:
        detector = MotionPunchDetector(threshold=args.motion_threshold)
    else:
        detector = PunchDetector(extended=args.extended, max_duration=args.max_duration)
    combo = ComboCounter()
    player = HusPlayer(args.sounds)
    popups = []
    total = 0
    trail = np.zeros_like(detector.moving) if args.close_up else None
    rng = np.random.default_rng()

    # Close-up mode works on raw motion and doesn't need the pose model.
    with nullcontext() if args.close_up else create_landmarker() as landmarker:
        start = time.monotonic()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if from_camera:
                frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
                now = time.monotonic() - start
            else:
                now = frame_index / file_fps
                frame_index += 1

            if args.close_up:
                punches = detector.update(frame, now)
                trail = np.maximum(trail * TRAIL_FADE, detector.moving)
                draw_trail(frame, trail)
            else:
                punches = punches_from_pose(landmarker, detector, frame, now)

            for punch in punches:
                total += 1
                combo.add(punch)
                player.play()
                height, width = frame.shape[:2]
                x, y = int(punch.where[0] * width), int(punch.where[1] * height)
                popups.append(Popup(x, y, now, POPUP_COLORS[total % len(POPUP_COLORS)]))
                if args.debug:
                    print(f"{now:6.2f}s  {punch.arm:5}  combo {combo.count}")

            popups = [p for p in popups if now - p.born < POPUP_SECONDS]
            draw_popups(frame, popups, now)
            frame = shake(frame, popups, now, rng)
            draw_hud(frame, total, combo, detector, now, args.debug)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    capture.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Shadowbox at your webcam and every punch goes HUS.")
    parser.add_argument("--source", default="0", help="camera index or path to a video file (default: 0)")
    parser.add_argument("--sounds", default="sounds", help="folder with hus*.wav clips (default: sounds)")
    parser.add_argument(
        "--extended", type=float, default=0.85, help="how straight the arm must get to count, 0-1 (default: 0.85)"
    )
    parser.add_argument(
        "--max-duration", type=float, default=0.35, help="seconds a punch may take from guard (default: 0.35)"
    )
    parser.add_argument(
        "--close-up",
        action="store_true",
        help="for when you're close to the camera and your elbows are out of frame: count bursts of motion "
        "instead of tracking your arms",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.03,
        help="close-up mode: share of the frame that has to move to count as a punch (default: 0.03)",
    )
    parser.add_argument("--debug", action="store_true", help="show what the detector measures and log punches")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
