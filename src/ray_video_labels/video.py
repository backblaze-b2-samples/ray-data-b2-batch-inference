"""Decode a clip from bytes with PyAV and sample frames at a fixed interval.

Works on container formats (MP4, MOV, MKV) and on raw Annex-B H.264/HEVC streams, which carry no
timestamps: their frame times come from the frame index and the stream's frame rate (from the
bitstream's timing info when present, otherwise `raw_fps`). Nothing is remuxed or written to disk.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import av
import numpy as np

RAW_FORMATS = {".hevc": "hevc", ".h265": "hevc", ".265": "hevc", ".h264": "h264", ".264": "h264"}
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".m4v", ".webm", *RAW_FORMATS)

# Frames go to the models at most this many pixels on the long side; boxes are stored normalized.
MAX_SIDE = 960


@dataclass
class SampledClip:
    codec: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    frames: list[np.ndarray] = field(default_factory=list)  # RGB uint8, long side <= MAX_SIDE
    frame_indices: list[int] = field(default_factory=list)
    frame_times: list[float] = field(default_factory=list)


def raw_format(key: str) -> str | None:
    lower = key.lower()
    for suffix, fmt in RAW_FORMATS.items():
        if lower.endswith(suffix):
            return fmt
    return None


def is_video_key(key: str) -> bool:
    return key.lower().endswith(VIDEO_SUFFIXES)


def sample_frames(data: bytes, key: str, every_s: float = 2.0, max_frames: int = 16,
                  raw_fps: float | None = None) -> SampledClip:
    """Decode `data` and keep one frame every `every_s` seconds (the first frame included)."""
    fmt = raw_format(key)
    with av.open(io.BytesIO(data), format=fmt, mode="r") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        ctx = stream.codec_context
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        fps = float(raw_fps) if (fmt and raw_fps) else (float(rate) if rate else 0.0)
        if fps <= 0:
            fps = float(raw_fps or 25.0)
        clip = SampledClip(codec=ctx.name, width=ctx.width, height=ctx.height, fps=fps,
                           frame_count=0, duration_s=0.0)
        next_t = 0.0
        last_t = 0.0
        for index, frame in enumerate(container.decode(stream)):
            t = index / fps if (fmt or frame.time is None) else float(frame.time)
            last_t = t
            clip.frame_count = index + 1
            if t + 1e-6 >= next_t and len(clip.frames) < max_frames:
                clip.frames.append(_to_rgb(frame))
                clip.frame_indices.append(index)
                clip.frame_times.append(round(t, 3))
                next_t = t + every_s
        clip.duration_s = round(last_t + 1.0 / fps, 3) if clip.frame_count else 0.0
    if not clip.frames:
        raise ValueError("no decodable video frames")
    return clip


def _to_rgb(frame: av.VideoFrame) -> np.ndarray:
    w, h = frame.width, frame.height
    scale = min(1.0, MAX_SIDE / max(w, h))
    if scale < 1.0:
        w, h = int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)
        frame = frame.reformat(width=w, height=h, format="rgb24")
        return frame.to_ndarray()
    return frame.to_ndarray(format="rgb24")
