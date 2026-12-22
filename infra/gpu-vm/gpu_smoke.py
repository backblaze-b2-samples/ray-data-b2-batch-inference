"""GPU smoke check, no B2 needed: label the example clips with both models on CUDA.

Prints one line per clip and the timing; exits non-zero when CUDA is missing, a clip fails to
decode, or the boxes miss the cars that every example clip shows.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

from ray_video_labels.models import ModelLabeler
from ray_video_labels.video import sample_frames

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: torch sees no CUDA device", file=sys.stderr)
        return 1
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}")
    t0 = time.time()
    labeler = ModelLabeler(device="cuda")
    print(f"models loaded on cuda in {time.time() - t0:.1f} s")
    failures = 0
    clips = sorted((ROOT / "examples" / "capture").iterdir())
    t1 = time.time()
    for path in clips:
        clip = sample_frames(path.read_bytes(), path.name, raw_fps=20)
        tags = labeler.tag(clip.frames)
        boxes = labeler.boxes(clip.frames)
        cars = sum(b["label"] == "car" for frame in boxes for b in frame)
        print(f"{path.name}: {clip.codec}, {len(clip.frames)} keyframes, "
              f"tags {[t['label'] for t in tags]}, {cars} car boxes")
        failures += cars == 0
    elapsed = time.time() - t1
    print(f"{len(clips)} clips in {elapsed:.1f} s ({len(clips) / elapsed:.2f} clips/s, one process, no Ray)")
    if failures:
        print(f"FAIL: {failures} clips without car boxes", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
