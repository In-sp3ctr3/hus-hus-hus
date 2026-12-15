"""Mark every punch in a recorded session.

Record a session first:

    hushus --close-up --record session.mp4

then label it:

    python scripts/label_punches.py session.mp4

The video plays at quarter speed. Tap Space each time a fist goes out, so a
1-2-3 combo is three taps. Marks are saved next to the video as
session.punches.json after every change, so you can stop and resume.

    Space  mark a punch here        K      pause / play
    X      delete the nearest mark  , .    step one frame (when paused)
    J L    jump back / ahead 1 s    Q      save and quit
"""

import argparse
import json
from pathlib import Path

import cv2

DISPLAY_WIDTH = 960
FLASH_FRAMES = 2  # how long "PUNCH" shows around a mark
DELETE_RADIUS = 6  # frames either side of the playhead that X looks for a mark in


class Video:
    """Frame-accurate access to a video file, reading ahead sequentially when it can."""

    def __init__(self, path):
        self._capture = cv2.VideoCapture(str(path))
        self.fps = self._capture.get(cv2.CAP_PROP_FPS) or 30
        self.length = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next = 0

    def frame(self, index):
        if index != self._next:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self._capture.read()
        self._next = index + 1
        if not ok:
            return None
        height = round(frame.shape[0] * DISPLAY_WIDTH / frame.shape[1])
        return cv2.resize(frame, (DISPLAY_WIDTH, height))


def draw(frame, index, video, marks, paused):
    height = frame.shape[0]
    if any(abs(index - mark) <= FLASH_FRAMES for mark in marks):
        cv2.rectangle(frame, (0, 0), (DISPLAY_WIDTH - 1, height - 1), (0, 0, 255), 10)
        put_text(frame, "PUNCH", (DISPLAY_WIDTH // 2 - 70, 80), 1.6)
    put_text(frame, f"{index / video.fps:6.2f}s  {len(marks)} punches{'  PAUSED' if paused else ''}", (15, 35), 0.8)
    put_text(frame, "Space punch  K pause  X delete  , . step  J L 1s  Q quit", (15, height - 45), 0.6)

    # Timeline: a tick per mark and the playhead.
    bar = height - 20
    cv2.line(frame, (10, bar), (DISPLAY_WIDTH - 10, bar), (200, 200, 200), 2)
    def to_x(frame_index):
        return 10 + int((DISPLAY_WIDTH - 20) * frame_index / max(1, video.length - 1))

    for mark in marks:
        cv2.line(frame, (to_x(mark), bar - 8), (to_x(mark), bar + 8), (0, 0, 255), 2)
    cv2.circle(frame, (to_x(index), bar), 6, (255, 255, 255), -1)


def put_text(frame, text, origin, scale):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--speed", type=float, default=0.25, help="playback speed (default: 0.25)")
    args = parser.parse_args()

    marks_path = args.video.with_suffix(".punches.json")
    video = Video(args.video)
    marks = set(json.loads(marks_path.read_text())["punches"]) if marks_path.exists() else set()
    index = max(0, max(marks, default=0) - round(video.fps))  # resume a second before the last mark
    paused = False
    delay = max(1, int(1000 / (video.fps * args.speed)))

    while 0 <= index < video.length:
        frame = video.frame(index)
        if frame is None:
            break
        draw(frame, index, video, marks, paused)
        cv2.imshow("label punches", frame)
        key = cv2.waitKey(0 if paused else delay) & 0xFF

        changed = True
        if key == ord(" "):
            marks.add(index)
        elif key == ord("x"):
            nearby = [mark for mark in marks if abs(mark - index) <= DELETE_RADIUS]
            if nearby:
                marks.remove(min(nearby, key=lambda mark: abs(mark - index)))
        else:
            changed = False

        if changed:
            marks_path.write_text(json.dumps({"fps": video.fps, "punches": sorted(marks)}))
        if key == ord("q"):
            break
        if key == ord("k"):
            paused = not paused
            continue
        step = {ord(","): -1, ord("."): 1, ord("j"): -round(video.fps), ord("l"): round(video.fps)}.get(key)
        if step is not None:
            index = min(max(0, index + step), video.length - 1)
        elif not paused:
            index += 1

    cv2.destroyAllWindows()
    print(f"{len(marks)} punches marked. Saved {marks_path}.")


if __name__ == "__main__":
    main()
