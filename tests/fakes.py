"""Test doubles that Ray workers can unpickle (registered by value in conftest)."""

from __future__ import annotations

import fractions
import io
import os

import av
import numpy as np


class FakeLabeler:
    """Stands in for ModelLabeler: deterministic tags and one box per keyframe, no downloads.

    If the file named by FAKE_LABELER_FAIL_ON exists, the first clip whose frames are mostly
    red fails the batch, which interrupts the Ray job like a crash.
    """

    def __init__(self, device: str = "cpu", tags: dict | None = None, box_threshold: float = 0.5,
                 prompt: str = "{}"):
        self.device = "cpu"
        self.tags = tags or {"scene": ["a highway", "a city street"]}

    def tag(self, frames):
        mean = float(np.mean(frames[0][..., 0]))
        if os.environ.get("FAKE_LABELER_FAIL_ON") and os.path.exists(os.environ["FAKE_LABELER_FAIL_ON"]) \
                and mean > 200:
            raise RuntimeError("simulated crash")
        return [{"group": g, "label": labels[0], "score": 0.9} for g, labels in self.tags.items()]

    def boxes(self, frames):
        return [[{"label": "car", "score": 0.8, "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}] for _ in frames]


def make_clip(seconds: float = 3.0, fps: int = 10, color=(40, 120, 200), size=(160, 96),
              codec: str = "mpeg4", fmt: str = "mp4") -> bytes:
    """A small synthetic clip: a solid color with a moving bar, encoded in memory."""
    buf = io.BytesIO()
    out = av.open(buf, "w", format=fmt)
    stream = out.add_stream(codec, rate=fps)
    stream.codec_context.width, stream.codec_context.height = size
    stream.codec_context.pix_fmt = "yuv420p"
    stream.codec_context.time_base = fractions.Fraction(1, fps)
    for i in range(int(seconds * fps)):
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[:] = color
        x = (i * 7) % size[0]
        img[:, x:x + 8] = 255
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame.pts = i
        for packet in stream.encode(frame):
            out.mux(packet)
    for packet in stream.encode():
        out.mux(packet)
    out.close()
    return buf.getvalue()
