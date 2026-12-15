"""Webcam loop: tracks your pose and hands, spots punches, plays a HUS for each one."""

import argparse
import itertools
import json
from dataclasses import dataclass, replace
from pathlib import Path
import queue
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from hushus.closeup import ClosePunchDetector
from hushus.overlay import draw_hand, draw_pose
from hushus.punches import ARMS, ComboCounter, PunchDetector
from hushus.sound import HusPlayer

MODEL_URLS = {
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task",
}
MODEL_DIR = Path.home() / ".cache" / "hushus"
WINDOW = "hus hus hus"
# Running both trackers on every frame is too slow for camera speed, so the
# one that only draws runs every other frame and reuses its last result, which
# is one frame old and doesn't show. In pose mode that's the hand tracker; in
# close-up mode the punch model needs the hands, so the pose tracker.
EVERY_OTHER = 2
POPUP_SECONDS = 0.8
# BGR, cycled per punch so a combo doesn't read as one blob.
POPUP_COLORS = [(0, 215, 255), (90, 90, 255), (255, 170, 60)]
FONT = cv2.FONT_HERSHEY_DUPLEX


@dataclass
class Popup:
    x: int
    y: int
    born: float
    color: tuple


class Recorder:
    """Saves raw frames to an .mp4 and their real times to a .times.json beside it.

    Encoding runs on a background thread, so recording doesn't slow the app
    down and the footage matches what the detector sees live. The file's own
    frame rate is nominal: webcams drop frames, so replays use the saved times.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.times = []
        # ponytail: unbounded, fine while the encoder keeps up; bound it if memory grows.
        self._frames = queue.Queue()
        self._thread = threading.Thread(target=self._write)
        self._thread.start()

    def add(self, frame, now):
        self.times.append(round(now, 4))
        self._frames.put(frame)

    def _write(self):
        writer = None
        while (frame := self._frames.get()) is not None:
            if writer is None:
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 30, frame.shape[1::-1])
            writer.write(frame)
        if writer is not None:
            writer.release()

    def close(self):
        self._frames.put(None)
        self._thread.join()
        self.path.with_suffix(".times.json").write_text(json.dumps(self.times))
        if len(self.times) > 1:
            seconds = self.times[-1] - self.times[0]
            print(f"Saved {self.path}: {len(self.times)} frames over {seconds:.1f} s ({len(self.times) / seconds:.1f} fps).")


def model_path(name):
    url = MODEL_URLS[name]
    path = MODEL_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"Downloading the {name} model...", flush=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    return str(path)


def draw_popups(frame, popups, now):
    for popup in popups:
        age = (now - popup.born) / POPUP_SECONDS
        layer = frame.copy()
        origin = (popup.x - 60, popup.y - 40 - int(80 * age))
        cv2.putText(layer, "HUS", origin, FONT, 2.2, (0, 0, 0), 12, cv2.LINE_AA)
        cv2.putText(layer, "HUS", origin, FONT, 2.2, popup.color, 5, cv2.LINE_AA)
        cv2.addWeighted(layer, 1 - age, frame, age, 0, dst=frame)


def draw_hud(frame, total, combo, detector, now, fps, debug):
    cv2.putText(frame, f"punches {total}", (20, 40), FONT, 1, (255, 255, 255), 2, cv2.LINE_AA)
    fps_text = f"{fps:.0f} FPS"
    cv2.putText(frame, fps_text, (frame.shape[1] - 130, 40), FONT, 0.8, (120, 255, 0), 2, cv2.LINE_AA)
    if combo.active(now) and combo.count > 1:
        cv2.putText(frame, f"{combo.count} combo", (20, 110), FONT, 2.2, (0, 0, 0), 10, cv2.LINE_AA)
        cv2.putText(frame, f"{combo.count} combo", (20, 110), FONT, 2.2, (0, 215, 255), 4, cv2.LINE_AA)
    if debug:
        for row, text in enumerate(detector.readout()):
            cv2.putText(frame, text, (20, frame.shape[0] - 20 - 30 * row), FONT, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def create_pose_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path("pose")),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.PoseLandmarker.create_from_options(options)


def create_hand_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path("hand")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def punches_from_pose(detector, pose, now):
    if not pose.pose_landmarks:
        return []
    wrists = pose.pose_landmarks[0]
    return [
        replace(punch, where=(wrists[ARMS[punch.arm][2]].x, wrists[ARMS[punch.arm][2]].y))
        for punch in detector.update(pose.pose_world_landmarks[0], now)
    ]


def run(args):
    source = int(args.source) if args.source.isdigit() else args.source
    from_camera = isinstance(source, int)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Couldn't open video source {args.source!r}.")
    # POS_MSEC is unreliable on some backends, and the landmarker rejects
    # timestamps that don't increase, so time files by the times saved with
    # a recording, or else by frame count.
    file_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    times_path = Path(args.source).with_suffix(".times.json")
    file_times = json.loads(times_path.read_text()) if not from_camera and times_path.exists() else None
    frame_index = 0
    recorder = Recorder(args.record) if args.record else None

    if args.close_up:
        detector = ClosePunchDetector(threshold=args.threshold)
    else:
        detector = PunchDetector(extended=args.extended, max_duration=args.max_duration)
    combo = ComboCounter()
    player = HusPlayer(args.sounds)
    popups = []
    total = 0
    fps = 0.0
    previous = None
    pose = hands = None
    pose_every, hand_every = (EVERY_OTHER, 1) if args.close_up else (1, EVERY_OTHER)

    with create_pose_landmarker() as pose_landmarker, create_hand_landmarker() as hand_landmarker:
        start = time.monotonic()
        for tick in itertools.count():
            ok, frame = capture.read()
            if not ok:
                break
            if from_camera:
                frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
                now = time.monotonic() - start
            else:
                now = file_times[frame_index] if file_times else frame_index / file_fps
                frame_index += 1

            if recorder is not None:
                recorder.add(frame.copy(), now)  # before anything is drawn on it

            if previous is not None and now > previous:
                fps = 0.9 * fps + 0.1 / (now - previous) if fps else 1 / (now - previous)
            previous = now

            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if tick % pose_every == 0:
                pose = pose_landmarker.detect_for_video(image, int(now * 1000))
            if tick % hand_every == 0:
                hands = hand_landmarker.detect_for_video(image, int(now * 1000))

            # Before drawing anything, or the overlay itself would count as motion.
            if args.close_up:
                punches = detector.update(frame, now, hands.hand_landmarks)
            else:
                punches = punches_from_pose(detector, pose, now)

            if pose.pose_landmarks:
                draw_pose(frame, pose.pose_landmarks[0])
            for landmarks, handedness in zip(hands.hand_landmarks, hands.handedness):
                draw_hand(frame, landmarks, handedness[0].category_name, handedness[0].score)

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
            draw_hud(frame, total, combo, detector, now, fps, args.debug)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    capture.release()
    if recorder is not None:
        recorder.close()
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
        help="for when you're close to the camera and your elbows are out of frame: a model trained on "
        "labelled punches spots them from motion and the hand tracker",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="close-up mode: how sure the model must be to count a punch, 0-1 (default: 0.7)",
    )
    parser.add_argument("--record", metavar="PATH", help="save the raw camera feed to an .mp4, to replay with --source")
    parser.add_argument("--debug", action="store_true", help="show what the detector measures and log punches")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
