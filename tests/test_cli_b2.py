"""The CLI against a local S3 server: cleanup after interruptions, --json output, --prompt, make demo."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ray_video_labels import cli
from ray_video_labels.errors import ConfigError
from ray_video_labels.models import PROMPT, tag_prompts
from ray_video_labels.pipeline import LabelOptions, run_labeling
from ray_video_labels.storage import Bucket
from tests.fakes import FakeLabeler, make_clip

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli_env(buckets, monkeypatch, tmp_path):
    """The CLI reads the test buckets' credentials from the environment (no .env in this folder)."""
    src, dst = buckets
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "B2_APPLICATION_KEY_ID": src.creds.key_id, "B2_APPLICATION_KEY": src.creds.key,
        "B2_BUCKET_NAME": src.name, "B2_REGION": src.creds.region,
        "B2_APPLICATION_KEY_ID_2": dst.creds.key_id, "B2_APPLICATION_KEY_2": dst.creds.key,
        "B2_BUCKET_NAME_2": dst.name,
    }.items():
        monkeypatch.setenv(name, value)
    return src, dst


def clips_folder(tmp_path: Path, n: int) -> Path:
    folder = tmp_path / "clips"
    folder.mkdir()
    for i in range(n):
        (folder / f"c{i}.mp4").write_bytes(make_clip(seconds=1))
    return folder


def keys(bucket: Bucket, prefix: str) -> list[str]:
    return [o["Key"][len(prefix):] for o in bucket.list(prefix)]


def unfinished_uploads(bucket: Bucket, prefix: str) -> list[str]:
    return [u["Key"] for u in bucket.client.list_multipart_uploads(Bucket=bucket.name, Prefix=prefix).get("Uploads", [])]


def test_clips_uploaded_before_an_interruption_are_cleaned_up(cli_env, prefix, tmp_path, monkeypatch, capsys):
    src, _ = cli_env
    folder = clips_folder(tmp_path, 4)
    real_put, puts = Bucket.put, []

    def interrupt_on_third_clip(self, key, body, content_type="application/octet-stream"):
        if "/capture/" in key:
            puts.append(key)
            if len(puts) == 3:
                raise KeyboardInterrupt
        return real_put(self, key, body, content_type)

    monkeypatch.setattr(Bucket, "put", interrupt_on_third_clip)
    assert cli.main(["upload", str(folder), "--prefix", prefix, "--collection", "c", "--date", "2026-01-01"]) == 130
    monkeypatch.setattr(Bucket, "put", real_put)
    assert len([k for k in keys(src, prefix) if k.startswith("capture/")]) == 2

    # A second upload finishes the rest; cleanup then removes all four clips and the ledger.
    assert cli.main(["upload", str(folder), "--prefix", prefix, "--collection", "c", "--date", "2026-01-01"]) == 0
    assert cli.main(["cleanup", "--prefix", prefix]) == 0
    assert keys(src, prefix) == []


def test_cleanup_aborts_unfinished_multipart_uploads(cli_env, prefix, capsys):
    """An interrupted Parquet write leaves a multipart upload that object listings do not show."""
    src, dst = cli_env
    for bucket, key in ((src, f"{prefix}labels/run-1/collection=c/date=2026-01-01/part-0.parquet"),
                        (dst, f"{prefix}deliveries/demo/v1/labels/part-0.parquet")):
        up = bucket.client.create_multipart_upload(Bucket=bucket.name, Key=key)
        bucket.client.upload_part(Bucket=bucket.name, Key=key, UploadId=up["UploadId"], PartNumber=1, Body=b"x" * 1024)
    assert cli.main(["cleanup", "--prefix", prefix, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["aborted_uploads"] == 2
    assert unfinished_uploads(src, prefix) == [] and unfinished_uploads(dst, prefix) == []


def test_an_interrupted_attempt_aborts_its_unfinished_uploads(buckets, prefix):
    from ray_video_labels.pipeline import _finish_attempt

    src, _ = buckets
    base = f"{prefix}labels/run-1/"
    up = src.client.create_multipart_upload(Bucket=src.name, Key=base + "collection=c/date=d/part.parquet")
    src.client.upload_part(Bucket=src.name, Key=base + "collection=c/date=d/part.parquet",
                           UploadId=up["UploadId"], PartNumber=1, Body=b"x")
    report = {"attempts": []}
    _finish_attempt(src, base, report, {"status": "interrupted"}, "run-1", prefix, 0.0, None, set())
    assert unfinished_uploads(src, prefix) == []


def test_show_and_cleanup_print_json(ray_local, cli_env, prefix, capsys):
    src, _ = cli_env
    for i in range(2):
        src.put(f"{prefix}capture/drive/2026-01-01/c{i}.mp4", make_clip())
    run = run_labeling(src, prefix, None, LabelOptions(), labeler_factory=FakeLabeler)
    capsys.readouterr()

    assert cli.main(["show", "--prefix", prefix, "--run-id", run.run_id, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["clips"] == 2 and [c["clip_key"] for c in shown["labels"]] == [
        "capture/drive/2026-01-01/c0.mp4", "capture/drive/2026-01-01/c1.mp4"]
    assert shown["labels"][0]["tags"][0]["label"] == "a highway" and shown["labels"][0]["boxes"]

    assert cli.main(["cleanup", "--prefix", prefix, "--json"]) == 0
    cleaned = json.loads(capsys.readouterr().out)
    assert cleaned["prefix"] == prefix and cleaned["deleted_versions"] > 0


def test_demo_prints_json(cli_env, prefix, tmp_path, monkeypatch, capsys, isolated_delivery):
    import ray_video_labels.pipeline as pipeline

    real = pipeline.run_labeling
    monkeypatch.setattr(pipeline, "run_labeling",
                        lambda *a, **k: real(*a, **{**k, "labeler_factory": FakeLabeler}))
    assert cli.main(["demo", "--prefix", prefix, "--examples", str(clips_folder(tmp_path, 2)),
                     "--json", "--device", "cpu"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["prefix"] == prefix and len(out["labels"]) == 2
    assert out["receipt"]["key_isolation"]["isolated"] is True
    assert out["report"]["totals"]["clips"] == 2
    assert cli.main(["cleanup", "--prefix", prefix]) == 0


def test_prompt_is_configurable_and_part_of_the_run():
    assert tag_prompts(PROMPT, ["fog"]) == ["a dashcam photo of fog."]
    assert tag_prompts("a photo of {} taken by a warehouse robot.", ["a pallet"]) == [
        "a photo of a pallet taken by a warehouse robot."]
    with pytest.raises(ConfigError, match="exactly once"):
        tag_prompts("no placeholder", ["x"])
    args = cli.build_parser().parse_args(["label", "--prefix", "p/", "--prompt", "an aerial photo of {}."])
    opts = cli._label_options(args)
    assert opts.prompt == "an aerial photo of {}." and opts.params()["prompt"] == opts.prompt


def test_label_rejects_a_prompt_without_placeholder(cli_env, prefix, capsys):
    assert cli.main(["label", "--prefix", prefix, "--prompt", "a photo"]) == 2
    assert "exactly once" in capsys.readouterr().err


def test_make_demo_passes_the_prefix():
    out = subprocess.run(["make", "-n", "demo", "PREFIX=my-root/demo/"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    assert '--prefix "my-root/demo/"' in out
    out = subprocess.run(["make", "-n", "demo", "B2_SAMPLE_ROOT=my-root/"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    assert '--prefix "my-root/"' in out


def test_upload_rejects_two_files_with_the_same_name(cli_env, prefix, tmp_path, capsys):
    src, _ = cli_env
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "clip.mp4").write_bytes(make_clip())
    assert cli.main(["upload", str(tmp_path / "a"), str(tmp_path / "b"), "--prefix", prefix,
                     "--collection", "c", "--date", "2026-01-01"]) == 2
    assert "Two files are named clip.mp4" in capsys.readouterr().err
    assert keys(src, prefix) == []
