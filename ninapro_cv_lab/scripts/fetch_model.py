"""Download Google's MediaPipe hand landmarker bundle into assets/."""

from pathlib import Path
from urllib.request import urlretrieve

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "assets" / "hand_landmarker.task"
    target.parent.mkdir(exist_ok=True)
    urlretrieve(URL, target)
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
