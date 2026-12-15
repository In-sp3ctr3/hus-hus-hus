# hus hus hus

Shadowbox at your webcam and every punch goes *HUS*. Throw a one-two-three
and you get the full *hus, hus, hus*.

It tracks your upper body with MediaPipe's pose model and your hands with its
hand model, draws the skeletons it sees, and counts a punch whenever an arm
snaps from your guard to fully extended.
Punches thrown within a second of each other build a combo.

Inspired by [zoeRam1/husshuss](https://github.com/zoeRam1/husshuss), which does
the same thing for dabs.

## Setup

Runs on macOS and Linux with Python 3.10–3.12. Fetching the sound needs
`yt-dlp` and `ffmpeg`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
./scripts/fetch_sounds.sh
```

The sound clip isn't redistributed here, so `fetch_sounds.sh` downloads it and
cuts it into `sounds/hus1.wav` … `hus6.wav`. Each punch plays the next one.

## Run

```bash
hushus
```

Run it from the repo root so it finds `sounds/`. Stand far enough back that your head, shoulders and both arms are in frame,
fists included when your arms are out. About 2 m works for a laptop camera.
The first run downloads the pose and hand models (about 17 MB together) to
`~/.cache/hushus`.
Press `Q` or `Esc` to quit. On macOS, allow camera access for your terminal
if it asks.

### Close-up mode

If you can't get that far back, for example the laptop has to stay on your
desk, use close-up mode:

```bash
hushus --close-up
```

The trackers still draw your skeleton and hands, but they don't decide what
counts. A small model does: for each frame it looks at where in the picture
things moved and where the hand tracker sees your hands, a few frames either
side, and decides whether a fist went out. It was trained on punches marked
by hand, combos and hooks included, and catches about 5 in 6 on sessions it
never saw. If it counts too much, raise `--threshold`; if it misses punches,
lower it.

### Training it on your own punches

The model ships trained on one person in one room. To train it on yours:

```bash
pip install -e '.[dev]'
hushus --close-up --record ~/Desktop/train1.mp4     # shadowbox for a minute; repeat a few times
python scripts/label_punches.py ~/Desktop/train1.mp4  # tap Space on every punch
python scripts/train_model.py ~/Desktop/train*.mp4
```

The training script scores each recording with a model trained on the others
before saving one trained on all of them to `src/hushus/punch_model.npz`.

## How punches are detected

For each arm, the app measures how straight it is: the distance from shoulder
to wrist divided by the length of the arm. That's about 0.5 in a guard and
close to 1.0 when the arm is locked out, regardless of how far you are from
the camera. It uses MediaPipe's 3D world landmarks, so a jab thrown straight
at the lens still counts even though your hand barely moves on screen.

A punch counts when the arm goes from guard (below 0.65) to extended (0.85 or
more) within 0.35 seconds. The arm has to come back to guard before it can
punch again, so holding it out only counts once.

## Options

| Flag | Default | What it does |
| --- | --- | --- |
| `--extended` | `0.85` | How straight the arm has to get. Lower it if punches don't register. |
| `--max-duration` | `0.35` | Seconds a punch may take. Raise it if you punch slowly. |
| `--close-up` | off | Spot punches with the trained model instead of tracking your arms. |
| `--threshold` | `0.7` | Close-up mode: how sure the model must be to count a punch. |
| `--source` | `0` | Camera index, or a path to a video file. |
| `--sounds` | `sounds` | Folder with the `hus*.wav` clips. |
| `--record` | off | Saves the raw camera feed to an `.mp4`, with its frame times, to replay with `--source`. |
| `--debug` | off | Shows what the detector measures and prints punches to the terminal. |

`--debug` with `--source my-recording.mp4` is the easiest way to tune the
thresholds for your setup.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The detectors in `src/hushus/punches.py` and `src/hushus/closeup.py` don't
touch the camera or the trackers, so they're tested with plain landmark data,
synthetic frames and a stand-in model.

## License

MIT
