"""Label the bursts of motion in a recording as punches or not.

Record a session first:

    hushus --close-up --record session.mp4

then label it:

    python scripts/label_punches.py session.mp4

Every burst of motion is replayed slowly in a loop, with a red border on the
frame where the motion peaked. Press P if your fist was going out in a punch
and N if it wasn't (pulling back to guard, adjusting your hands, leaning).
One punch often shows up as two bursts, out and back; only the first is P. B goes back one,
Q saves and quits. Labels are saved next to the video as
session.labels.json after every key press, so you can stop and resume.
"""

import argparse
import json
from pathlib import Path

import cv2

from hushus.motion import MotionPunchDetector

# Looser than the app's settings, so nothing that might be a punch is missed.
# The model learns which of these are real.
CANDIDATE_THRESHOLD = 0.02
CANDIDATE_GAP = 0.15
BEFORE, AFTER = 0.4, 0.3  # seconds of video shown around each peak
DISPLAY_WIDTH = 960


def find_candidates(path):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    detector = MotionPunchDetector(threshold=CANDIDATE_THRESHOLD, min_gap=CANDIDATE_GAP, warmup=0)
    peaks = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        peaks += [round(punch.time * fps) for punch in detector.update(frame, index / fps)]
        index += 1
    capture.release()
    return peaks, fps


def read_clip(capture, peak, fps):
    first = max(0, peak - round(BEFORE * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    clip = []
    for index in range(first, peak + round(AFTER * fps) + 1):
        ok, frame = capture.read()
        if not ok:
            break
        height = round(frame.shape[0] * DISPLAY_WIDTH / frame.shape[1])
        frame = cv2.resize(frame, (DISPLAY_WIDTH, height))
        if index == peak:
            cv2.rectangle(frame, (0, 0), (DISPLAY_WIDTH - 1, height - 1), (0, 0, 255), 8)
        clip.append(frame)
    return clip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    args = parser.parse_args()

    labels_path = args.video.with_suffix(".labels.json")
    print("Finding bursts of motion...", flush=True)
    peaks, fps = find_candidates(args.video)
    saved = json.loads(labels_path.read_text())["labels"] if labels_path.exists() else {}
    labels = {int(frame): label for frame, label in saved.items()}

    capture = cv2.VideoCapture(str(args.video))
    position = next((i for i, peak in enumerate(peaks) if peak not in labels), len(peaks))
    while position < len(peaks):
        peak = peaks[position]
        clip = read_clip(capture, peak, fps)
        tick = 0
        while True:
            frame = clip[tick % len(clip)].copy()
            status = f"{position + 1}/{len(peaks)}  at {peak / fps:.1f}s  {labels.get(peak, 'unlabelled')}"
            for text, y in ((status, 35), ("P punch   N not   B back   Q quit", 70)):
                cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("label punches", frame)
            key = cv2.waitKey(int(2000 / fps)) & 0xFF  # half speed
            tick += 1
            if key in (ord("p"), ord("n")):
                labels[peak] = "punch" if key == ord("p") else "not"
                position += 1
                break
            if key == ord("b"):
                position = max(0, position - 1)
                break
            if key == ord("q"):
                position = len(peaks)
                break
        labels_path.write_text(json.dumps({"fps": fps, "labels": labels}, indent=1))

    capture.release()
    cv2.destroyAllWindows()
    punches = sum(label == "punch" for label in labels.values())
    print(f"{len(labels)}/{len(peaks)} labelled ({punches} punches). Saved {labels_path}.")


if __name__ == "__main__":
    main()
