"""Against real B2 (make test-live): two buckets, the real models, the installed CLI.

Needs the B2_* variables of .env.example (both buckets and keys). Everything goes under
LIVE_TEST_PREFIX, a root prefix both keys cover that holds nothing else (by default a fresh one,
which needs keys without a prefix restriction); the test removes what it wrote with cleanup.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ray_video_labels.config import delivery_credentials, source_credentials
from ray_video_labels.errors import ConfigError
from ray_video_labels.pipeline import LABEL_SCHEMA, read_label_table
from ray_video_labels.storage import Bucket, sha256
from tests.fakes import make_clip

from .conftest import EXAMPLES

pytestmark = pytest.mark.live
# The console script itself, so a signal reaches the CLI process and not a wrapper.
CLI = [str(Path(sys.executable).parent / "b2-video-labels")]
N_CLIPS = 24


@pytest.fixture(scope="module")
def live():
    try:
        src = Bucket(source_credentials())
        dst = Bucket(delivery_credentials(), role="delivery")
    except ConfigError as exc:
        pytest.skip(f"live tests need B2 credentials: {exc}")
    prefix = os.environ.get("LIVE_TEST_PREFIX") or (
        "ray-data-b2-batch-inference/live-tests-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}/")
    prefix = prefix if prefix.endswith("/") else prefix + "/"
    # The delivery key covers only <prefix>deliveries/ (docs/setup-b2.md), so list only there.
    if next(iter(src.list(prefix)), None) or next(iter(dst.list(prefix + "deliveries/")), None):
        pytest.fail(f"LIVE_TEST_PREFIX {prefix} is not empty in one of the buckets: the live tests "
                    "write and then delete under it, so give them a root that holds nothing else.")
    return src, dst, prefix


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run([*CLI, *args], capture_output=True, text=True, timeout=1800)
    if check and out.returncode != 0:
        raise AssertionError(f"{args[0]} exited {out.returncode}: {out.stderr[-2000:]}")
    return out


def test_label_interrupt_resume_release_deliver_cleanup(live, tmp_path):
    src, dst, prefix = live
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for i in range(N_CLIPS - 1):
        (clips_dir / f"gen-{i:02d}.mp4").write_bytes(make_clip(seconds=8, color=(30 + 8 * i, 90, 160)))
    (clips_dir / "drive-raw.hevc").write_bytes((EXAMPLES / "clip-05-raw.hevc").read_bytes())
    try:
        run("upload", "--prefix", prefix, "--collection", "test", "--date", "2026-01-01", str(clips_dir))

        # Interrupt labeling (SIGTERM) once the first Parquet partition is in B2, then resume.
        label = ["label", "--prefix", prefix, "--batch-size", "1", "--sample-every", "1"]
        proc = subprocess.Popen([*CLI, *label],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        run_id, deadline = None, time.time() + 900
        while time.time() < deadline and proc.poll() is None:
            if run_id is None:
                found = [o["Key"] for o in src.list(prefix + "labels/") if o["Key"].endswith("/_run.json")]
                if found:
                    run_id = found[0].split("/")[-2]
            elif any(o["Key"].endswith(".parquet") for o in src.list(f"{prefix}labels/{run_id}/")):
                proc.send_signal(signal.SIGTERM)  # what a preempted instance receives
                break
            time.sleep(0.3)
        _, err = proc.communicate(timeout=300)
        assert run_id, err[-2000:]
        assert proc.returncode == 130, f"label was not interrupted (exit {proc.returncode}): {err[-1500:]}"
        partial = read_label_table(src, prefix, run_id)["clip_key"].to_pylist()
        assert 0 < len(partial) < N_CLIPS and len(partial) == len(set(partial))

        resumed = json.loads(run(*label, "--run-id", run_id, "--json").stdout)
        table = read_label_table(src, prefix, run_id)
        keys = table["clip_key"].to_pylist()
        assert len(keys) == len(set(keys)) == N_CLIPS
        assert set(table["status"].to_pylist()) == {"ok"}
        for field in LABEL_SCHEMA:
            assert table.schema.field(field.name).type == field.type
        raw = [r for r in table.to_pylist() if r["clip_key"].endswith("drive-raw.hevc")][0]
        assert raw["codec"] == "hevc" and any(b["label"] == "car" for k in raw["keyframes"] for b in k["boxes"])
        report = resumed["report"]
        assert [a["status"] for a in report["attempts"]] == ["interrupted", "complete"]
        assert sum(a["clips_labeled"] for a in report["attempts"]) == N_CLIPS
        assert report["totals"]["bytes_read"] == sum(f.stat().st_size for f in clips_dir.iterdir())
        assert all(a["clips_per_second"] > 0 for a in report["attempts"])

        manifest_info = json.loads(run("release", "--prefix", prefix, "--run-id", run_id, "--name", "test",
                                       "--json").stdout)
        assert manifest_info["counts"]["clips"] == N_CLIPS
        receipt = json.loads(run("deliver", "--prefix", prefix, "--name", "test", "--json").stdout)
        assert receipt["key_isolation"] == {"list_source": "denied", "read_source": "denied", "isolated": True}

        manifest = json.loads(src.get(f"{prefix}releases/test/v1/manifest.json"))
        dprefix = f"{prefix}deliveries/test/v1/"
        delivered = sorted(o["Key"] for o in dst.list(prefix + "deliveries/"))
        assert delivered == sorted([dprefix + f["path"] for f in manifest["label_files"]] + [dprefix + "manifest.json"])
        for f in manifest["label_files"]:
            assert sha256(dst.get(dprefix + f["path"])) == f["sha256"]
        assert sha256(dst.get(dprefix + "manifest.json")) == receipt["manifest_sha256"]
    finally:
        out = run("cleanup", "--prefix", prefix, check=False)
    assert out.returncode == 0, out.stderr[-1500:]
    assert not list(src.list(prefix)) and not list(dst.list(prefix + "deliveries/"))
    # Nothing half-written either: an interrupted Parquet write leaves a multipart upload.
    assert not src.client.list_multipart_uploads(Bucket=src.name, Prefix=prefix).get("Uploads")


def test_access_denied_outside_the_delivery_key_scope_names_the_prefix(live):
    """The delivery key cannot write the source bucket: the error names the prefix and the guide."""
    src, dst, prefix = live
    probe = Bucket(dst.creds, role="delivery")
    probe.creds = type(dst.creds)(dst.creds.key_id, dst.creds.key, src.name, dst.creds.region)
    from ray_video_labels.errors import AccessDenied

    with pytest.raises(AccessDenied) as info:
        probe.put(prefix + "should-not-exist", b"x")
    assert re.search(re.escape(prefix), str(info.value)) and "setup-b2.md" in str(info.value)
