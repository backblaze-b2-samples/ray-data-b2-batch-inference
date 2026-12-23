"""Releases and delivery against a local S3 server."""

from __future__ import annotations

import json

import pytest
from botocore.exceptions import ClientError

from ray_video_labels import release as rel
from ray_video_labels.errors import IntegrityError, PrerequisiteError
from ray_video_labels.pipeline import LabelOptions, run_labeling
from ray_video_labels.storage import Bucket, sha256
from tests.fakes import FakeLabeler, make_clip


@pytest.fixture
def labeled(ray_local, buckets, prefix):
    src, _ = buckets
    for i in range(3):
        src.put(f"{prefix}capture/drive/2026-01-0{i + 1}/c{i}.mp4", make_clip())
    run = run_labeling(src, prefix, None, LabelOptions(), labeler_factory=FakeLabeler)
    return prefix, run.run_id


class Recording(Bucket):
    """Records the order of writes, to check that the manifest goes last."""

    def __init__(self, inner: Bucket):
        self.creds, self.role, self.client, self.puts = inner.creds, inner.role, inner.client, []

    def put(self, key, body, content_type="application/octet-stream"):
        self.puts.append(key)
        return super().put(key, body, content_type)


def test_release_copies_labels_and_writes_the_manifest_last(buckets, labeled):
    src, _ = buckets
    prefix, run_id = labeled
    recording = Recording(src)
    manifest = rel.create_release(recording, prefix, run_id, "drive")
    assert manifest["version"] == 1
    assert recording.puts[-1] == f"{prefix}releases/drive/v1/manifest.json"
    assert manifest["counts"] == {"label_files": 3, "clips": 3, "clips_ok": 3}
    for f in manifest["label_files"]:
        body = src.get(f"{prefix}releases/drive/v1/{f['path']}")
        assert sha256(body) == f["sha256"] and len(body) == f["size"]
    assert {c["key"] for c in manifest["clips"]} == {f"capture/drive/2026-01-0{i + 1}/c{i}.mp4" for i in range(3)}
    for c in manifest["clips"]:
        assert c["sha256"] == sha256(src.get(prefix + c["key"]))
    # A second release of the same name is v2.
    assert rel.create_release(src, prefix, run_id, "drive")["version"] == 2


def test_an_incomplete_run_cannot_be_released(buckets, labeled):
    src, _ = buckets
    prefix, run_id = labeled
    run_key = f"{prefix}labels/{run_id}/_run.json"
    run = json.loads(src.get(run_key))
    run["clips"].append({"key": "capture/drive/2026-01-09/missing.mp4", "size": 1})
    src.put(run_key, json.dumps(run).encode())
    with pytest.raises(IntegrityError, match="incomplete"):
        rel.create_release(src, prefix, run_id, "drive")


def test_delivery_holds_only_the_release_and_manifest_with_matching_checksums(buckets, labeled):
    src, dst = buckets
    prefix, run_id = labeled
    manifest = rel.create_release(src, prefix, run_id, "drive")
    recording = Recording(dst)
    receipt = rel.deliver(src, recording, prefix, "drive")
    dprefix = f"{prefix}deliveries/drive/v1/"
    assert recording.puts[-1] == dprefix + "manifest.json"
    keys = sorted(o["Key"] for o in dst.list(prefix))
    assert keys == sorted([dprefix + f["path"] for f in manifest["label_files"]] + [dprefix + "manifest.json"])
    for f in manifest["label_files"]:
        assert sha256(dst.get(dprefix + f["path"])) == f["sha256"]
    assert receipt["objects"] == 4 and receipt["files_verified"] == 3 and receipt["manifest_written_last"]
    stored = json.loads(src.get(f"{prefix}receipts/drive/v1.json"))
    assert stored["manifest_sha256"] == sha256(dst.get(dprefix + "manifest.json"))


def test_a_tampered_release_file_is_not_delivered(buckets, labeled):
    src, dst = buckets
    prefix, run_id = labeled
    manifest = rel.create_release(src, prefix, run_id, "tamper")
    victim = f"{prefix}releases/tamper/v1/{manifest['label_files'][0]['path']}"
    src.put(victim, b"not the labels")
    with pytest.raises(IntegrityError, match="does not match"):
        rel.deliver(src, dst, prefix, "tamper")
    assert not list(dst.list(f"{prefix}deliveries/tamper/v1/manifest.json"))


def test_deliver_without_a_release_is_a_prerequisite_error(buckets, prefix):
    src, dst = buckets
    with pytest.raises(PrerequisiteError, match="No release"):
        rel.deliver(src, dst, prefix, "nothing")


class DeniedClient:
    def list_objects_v2(self, **_):
        raise ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                          "ListObjectsV2")

    def get_object(self, **_):
        raise ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                          "GetObject")


def test_isolation_check_reports_denied_and_allowed(buckets, prefix, monkeypatch):
    src, dst = buckets
    src.put(prefix + "probe", b"x")
    # moto enforces no key scopes: the delivery key can read the source bucket here.
    allowed = rel.check_isolation(dst, src.name, prefix, prefix + "probe")
    assert allowed == {"list_source": "allowed", "read_source": "allowed", "isolated": False}
    monkeypatch.setattr(rel, "Bucket", lambda creds, role: type("B", (), {"client": DeniedClient()})())
    denied = rel.check_isolation(dst, src.name, prefix, prefix + "probe")
    assert denied == {"list_source": "denied", "read_source": "denied", "isolated": True}


def test_a_bad_delivery_key_is_reported_as_a_bad_key(buckets, labeled):
    """deliver keeps the error's kind: a mistyped delivery key is not reported as a prefix problem."""
    from botocore.exceptions import ConnectionClosedError

    from ray_video_labels.errors import AccessDenied

    src, dst = buckets
    prefix, run_id = labeled
    rel.create_release(src, prefix, run_id, "badkey")
    bad = Bucket(dst.creds, role="delivery")

    def invalid(**_):
        raise ClientError({"Error": {"Code": "InvalidAccessKeyId"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                          "ListObjectsV2")

    def closed(**_):
        raise ConnectionClosedError(endpoint_url="https://s3.xx-test-001.backblazeb2.com")

    bad.client.list_objects_v2, bad.client.get_object, bad.client.put_object = invalid, invalid, closed
    with pytest.raises(AccessDenied) as info:
        rel.deliver(src, bad, prefix, "badkey")
    assert info.value.invalid_key and "B2_APPLICATION_KEY_2" in str(info.value)
