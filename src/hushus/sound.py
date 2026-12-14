"""Fire-and-forget playback of the HUS clips, cycling through them in order."""

import itertools
from pathlib import Path
import shutil
import subprocess
import sys

# Command-line players that ship with macOS and most Linux desktops.
PLAYERS = ("afplay", "paplay", "aplay")


class HusPlayer:
    def __init__(self, folder):
        clips = sorted(Path(folder).glob("hus*.wav"))
        self._clips = itertools.cycle(clips)
        self._player = next((p for p in PLAYERS if shutil.which(p)), None)
        self.enabled = bool(clips) and (sys.platform == "win32" or self._player is not None)
        if not clips:
            print(f"No hus*.wav files in {folder}/, running muted. Run scripts/fetch_sounds.sh.")
        elif not self.enabled:
            print(f"No audio player found (tried {', '.join(PLAYERS)}), running muted.")

    def play(self):
        if not self.enabled:
            return
        clip = str(next(self._clips))
        if sys.platform == "win32":
            import winsound

            winsound.PlaySound(clip, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            # Don't wait for it to finish, or the video would stall.
            subprocess.Popen([self._player, clip], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
