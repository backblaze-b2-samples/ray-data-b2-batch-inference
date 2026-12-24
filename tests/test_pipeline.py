"""Ray Data labeling against a local S3 server: row counts, schema, partitions, resume."""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

from ray_video_labels.config import USER_AGENT
from ray_video_labels.errors import ConfigError, LabelingError, PrerequisiteError
from ray_video_labels.pipeline import (FILE_COLUMNS, LABEL_SCHEMA, LabelOptions, read_label_table,
                                       run_labeling)
from tests.fakes import FakeLabeler, make_clip

from .conftest import EXAMPLES


def upload_clips(src, prefix, clips: dict[str, bytes]) -> None:
    for name, body in clips.items():
        src.put(prefix + name, body)


def generated(n: int, red_at: int | None = None) -> dict[str, bytes]:
    out = {}
    for i in range(n):
        color = (230, 20, 20) if i == red_at else (40, 120, 200)
        day = "2026-01-01" if i % 2 == 0 else "2026-01-02"
        out[f"capture/drive/{day}/gen-{i:02d}.mp4"] = make_clip(color=color)
    return out


def test_labels_every_clip_once_with_the_schema(ray_local, buckets, prefix):
    src, _ = buckets
    clips = generated(5)
    clips["capture/drive/2026-01-01/raw.hevc"] = (EXAMPLES / "clip-05-raw.hevc").read_bytes()
    clips["capture/drive/2026-01-01/notes.txt"] = b"not a video"
    upload_clips(src, prefix, clips)

    result = run_labeling(src, prefix, None, LabelOptions(batch_size=2), labeler_factory=FakeLabeler)

    table = read_label_table(src, prefix, result.run_id)
    assert table.num_rows == 6 == result.clips_total
    assert sorted(table["clip_key"].to_pylist()) == sorted(k for k in clips if not k.endswith(".txt"))
    assert set(table["status"].to_pylist()) == {"ok"}
    for field in LABEL_SCHEMA:
        assert table.schema.field(field.name).type == field.type, field.name
    # Partitioned by collection and date, beside the footage.
    files = {r for r in table["_file"].to_pylist()}
    assert files and all(f.startswith("collection=drive/date=2026-01-0") for f in files)
    assert set(table["date"].to_pylist()) == {"2026-01-01", "2026-01-02"}
    # Raw HEVC: frame times from the frame index at --raw-fps 20 (no remux).
    raw = [r for r in table.to_pylist() if r["clip_key"].endswith("raw.hevc")][0]
    assert raw["codec"] == "hevc" and raw["frames_decoded"] == 200
    assert [k["time_s"] for k in raw["keyframes"]] == [0.0, 2.0, 4.0, 6.0, 8.0]
    # Report with throughput and bytes read.
    report = json.loads(src.get(f"{prefix}labels/{result.run_id}/_report.json"))
    attempt = report["attempts"][0]
    assert attempt["status"] == "complete" and attempt["clips_labeled"] == 6
    assert attempt["bytes_read"] == sum(len(v) for k, v in clips.items() if not k.endswith(".txt"))
    assert attempt["clips_per_second"] > 0 and attempt["gpu_utilization"] is None
    assert report["totals"]["clips"] == 6


def test_resume_after_a_crash_has_no_missing_or_duplicate_rows(ray_local, buckets, prefix, fail_marker):
    src, _ = buckets
    clips = generated(8, red_at=7)
    upload_clips(src, prefix, clips)
    fail_marker.touch()
    try:
        with pytest.raises(LabelingError) as info:
            run_labeling(src, prefix, None, LabelOptions(batch_size=1, actors=1),
                         labeler_factory=FakeLabeler)
    finally:
        fail_marker.unlink()
    assert "run the same command with --run-id" in str(info.value)
    run_id = str(info.value).split("--run-id ")[1].strip()
    partial = read_label_table(src, prefix, run_id)["clip_key"].to_pylist()
    assert len(partial) < 8

    result = run_labeling(src, prefix, run_id, LabelOptions(batch_size=1, actors=1),
                          labeler_factory=FakeLabeler)
    keys = read_label_table(src, prefix, run_id)["clip_key"].to_pylist()
    assert sorted(keys) == sorted(clips) and len(keys) == len(set(keys)) == 8
    assert result.clips_skipped == len(partial)
    report = json.loads(src.get(f"{prefix}labels/{run_id}/_report.json"))
    assert [a["status"] for a in report["attempts"]] == ["failed", "complete"]
    assert sum(a["clips_labeled"] for a in report["attempts"]) == 8


def test_resume_refuses_other_options(ray_local, buckets, prefix):
    src, _ = buckets
    upload_clips(src, prefix, generated(1))
    result = run_labeling(src, prefix, None, LabelOptions(), labeler_factory=FakeLabeler)
    with pytest.raises(ConfigError, match="sample_every_s"):
        run_labeling(src, prefix, result.run_id, LabelOptions(sample_every=1.0), labeler_factory=FakeLabeler)


def test_a_corrupt_clip_is_recorded_not_fatal(ray_local, buckets, prefix):
    src, _ = buckets
    clips = generated(2)
    clips["capture/drive/2026-01-01/broken.mp4"] = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    upload_clips(src, prefix, clips)
    result = run_labeling(src, prefix, None, LabelOptions(), labeler_factory=FakeLabeler)
    rows = {r["clip_key"]: r for r in read_label_table(src, prefix, result.run_id).to_pylist()}
    assert rows["capture/drive/2026-01-01/broken.mp4"]["status"] == "error"
    assert rows["capture/drive/2026-01-01/broken.mp4"]["error"].startswith("decode failed")
    assert result.report["totals"]["clips_error"] == 1


def test_no_clips_and_unknown_run_are_prerequisite_errors(ray_local, buckets, prefix):
    src, _ = buckets
    with pytest.raises(PrerequisiteError, match="No video clips"):
        run_labeling(src, prefix, None, LabelOptions(), labeler_factory=FakeLabeler)
    with pytest.raises(PrerequisiteError, match="No labeling run"):
        run_labeling(src, prefix, "nope", LabelOptions(), labeler_factory=FakeLabeler)


def test_every_request_carries_the_user_agent(ray_local, buckets, prefix, s3):
    """boto3 clients and the pyarrow filesystem in Ray workers both tag their requests."""
    src, _ = buckets
    upload_clips(src, prefix, generated(2))
    s3.agents.clear()
    run_labeling(src, prefix, None, LabelOptions(), labeler_factory=FakeLabeler)
    arrow = [a for a in s3.agents if a.startswith("aws-sdk-cpp")]
    boto = [a for a in s3.agents if a.startswith("Boto3")]
    assert arrow and boto
    assert all(f"app/{USER_AGENT}" in a for a in arrow), set(arrow)
    assert all(USER_AGENT in a for a in boto)


def test_file_columns_leave_partition_keys_to_the_path():
    assert "collection" not in FILE_COLUMNS and "date" not in FILE_COLUMNS
    assert isinstance(LABEL_SCHEMA.field("keyframes").type, pa.ListType)


def test_gpu_summary_is_none_without_gpu_samples():
    """On a GPU host, a run labeled on the CPU sampled no GPU: the report says none, not an empty entry."""
    from ray_video_labels.pipeline import summarize_gpu_samples

    assert summarize_gpu_samples({}) is None
    assert summarize_gpu_samples({"node-1:gpu0": []}) is None
    out = summarize_gpu_samples({"n:gpu0": [50, 70], "n:gpu1": [90]})
    assert out == {"per_gpu": {"n:gpu0": {"mean_pct": 60.0, "max_pct": 70, "samples": 2},
                               "n:gpu1": {"mean_pct": 90.0, "max_pct": 90, "samples": 1}}, "mean_pct": 70.0}


def test_gpu_labels_keep_identical_gpus_apart():
    """Two A16s on one node have the same name: the report keys them by index too."""
    from ray_video_labels.pipeline import GpuMonitor

    a, b = GpuMonitor.__new__(GpuMonitor), GpuMonitor.__new__(GpuMonitor)
    a.index, b.index, a.name, b.name = 0, 1, "NVIDIA A16", "NVIDIA A16"
    assert a.label("n1") != b.label("n1") and a.label("n1") == "n1:gpu0:NVIDIA A16"


def test_a_clip_with_frames_of_different_sizes_is_an_error_row(monkeypatch):
    """A failure part-way through a clip records that clip as an error, with every column the same length."""
    import numpy as np

    from ray_video_labels import pipeline
    from ray_video_labels.video import SampledClip

    def mixed(data, key, *_):
        if key.endswith("bad.mp4"):
            frames = [np.zeros((4, 6, 3), np.uint8), np.zeros((6, 4, 3), np.uint8)]
        else:
            frames = [np.zeros((4, 6, 3), np.uint8)] * 2
        return SampledClip("h264", 6, 4, 30.0, 60, 2.0, frames, [0, 30], [0.0, 1.0])

    monkeypatch.setattr(pipeline, "sample_frames", mixed)
    batch = {"bytes": [b"a", b"b"],
             "path": ["bkt/p/capture/c/2026-01-01/bad.mp4", "bkt/p/capture/c/2026-01-01/ok.mp4"]}
    out = pipeline.decode_batch(batch, "bkt/p/", 1.0, 8, 30.0).to_pydict()
    assert {len(v) for v in out.values()} == {2}
    assert out["error"][0].startswith("decode failed") and out["error"][1] == ""
    assert out["frame_shape"] == [[0, 0, 0, 0], [2, 4, 6, 3]]
