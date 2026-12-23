"""Configuration, CLI errors, frame sampling and model-loading safety. No network."""

from __future__ import annotations

import subprocess
import sys

import pytest
from botocore.exceptions import ClientError

from ray_video_labels import cli
from ray_video_labels.config import (Credentials, delivery_credentials, normalize_prefix,
                                     source_credentials)
from ray_video_labels.errors import AccessDenied, ConfigError
from ray_video_labels.models import DEFAULT_TAGS, load_safetensors_only, load_tag_vocabulary
from ray_video_labels.storage import s3_client, translate
from ray_video_labels.video import sample_frames
from tests.fakes import make_clip

from .conftest import EXAMPLES

ENV = {"B2_APPLICATION_KEY_ID": "id", "B2_APPLICATION_KEY": "secret", "B2_BUCKET_NAME": "bucket",
       "B2_REGION": "xx-test-001"}


def test_missing_variables_are_named():
    with pytest.raises(ConfigError, match="B2_APPLICATION_KEY, B2_BUCKET_NAME"):
        source_credentials({"B2_APPLICATION_KEY_ID": "x", "B2_REGION": "xx-test-001"})
    with pytest.raises(ConfigError, match="B2_APPLICATION_KEY_ID_2"):
        delivery_credentials(ENV)


def test_region_and_endpoint():
    creds = source_credentials(ENV)
    assert creds.endpoint == "https://s3.xx-test-001.backblazeb2.com"
    assert "secret" not in repr(creds) and "bucket" not in repr(creds)
    with pytest.raises(ConfigError, match="region part"):
        source_credentials({**ENV, "B2_REGION": "s3.xx-test-001.backblazeb2.com"})


def test_dotenv_fills_gaps(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("B2_APPLICATION_KEY_ID=from-file\nB2_APPLICATION_KEY='k'\n"
                                   "B2_BUCKET_NAME=b\nB2_REGION=yy-file-002\n")
    monkeypatch.chdir(tmp_path)
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "from-env")
    creds = source_credentials()
    assert (creds.key_id, creds.key, creds.region) == ("from-env", "k", "yy-file-002")


@pytest.mark.parametrize("value,expected", [("a/b", "a/b/"), ("/a/", "a/"), ("runs/2026-01-01/", "runs/2026-01-01/")])
def test_prefix_normalized(value, expected):
    assert normalize_prefix(value) == expected


@pytest.mark.parametrize("value", ["", "../x/", "a/../b/", "a//b/", "a b/"])
def test_bad_prefixes_rejected(value):
    with pytest.raises(ConfigError):
        normalize_prefix(value)


def test_boto3_client_sets_the_user_agent():
    client = s3_client(Credentials("id", "key", "bucket", "xx-test-001"))
    assert "b2ai-ray-data-batch-inference" in client.meta.config.user_agent_extra


def test_access_denied_names_the_prefix_and_the_setup_guide():
    exc = ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
    err = translate(exc, "runs/one/deliveries/", "delivery")
    assert isinstance(err, AccessDenied)
    assert "runs/one/deliveries/" in str(err) and "docs/setup-b2.md#if-it-does-not-work" in str(err)
    assert "B2_APPLICATION_KEY_ID_2" in str(err)


def test_cli_exit_codes_for_missing_configuration(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for k in list(ENV) + ["B2_APPLICATION_KEY_ID_2", "B2_APPLICATION_KEY_2", "B2_BUCKET_NAME_2"]:
        monkeypatch.delenv(k, raising=False)
    assert cli.main(["label", "--prefix", "runs/one/"]) == 2
    assert "Missing B2_APPLICATION_KEY_ID" in capsys.readouterr().err
    assert cli.main(["label", "--prefix", "../up/"]) == 2
    assert cli.main(["upload", "--prefix", "runs/one/", "--collection", "c", "--date", "2026-01-01",
                     str(tmp_path / "nothing")]) == 3


def test_help_and_version_print_only_their_text():
    out = subprocess.run([sys.executable, "-m", "ray_video_labels.cli", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("b2-video-labels ") and not out.stderr
    out = subprocess.run([sys.executable, "-m", "ray_video_labels.cli", "label", "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "--run-id" in out.stdout and not out.stderr


def test_samples_frames_from_containers_and_raw_hevc():
    mp4 = sample_frames((EXAMPLES / "clip-01-hevc.mp4").read_bytes(), "clip-01-hevc.mp4")
    assert mp4.codec == "hevc" and mp4.frame_times == [0.0, 2.0, 4.0, 6.0, 8.0]
    raw = sample_frames((EXAMPLES / "clip-05-raw.hevc").read_bytes(), "x/clip.hevc", raw_fps=20)
    assert raw.codec == "hevc" and raw.frame_count == 200 and raw.frame_times[-1] == 8.0
    assert max(raw.frames[0].shape[:2]) <= 960
    small = sample_frames(make_clip(seconds=3, fps=10), "a.mp4", every_s=1.0, max_frames=2)
    assert len(small.frames) == 2 and small.frame_times == [0.0, 1.0]


def test_undecodable_bytes_raise():
    with pytest.raises(Exception):
        sample_frames(b"definitely not video", "a.mp4")


def test_pickled_weights_are_refused(tmp_path):
    """Model loading never unpickles: only safetensors files are accepted."""
    for name in ("open_clip_pytorch_model.bin", "model.pt", "weights.pkl"):
        path = tmp_path / name
        path.write_bytes(b"\x80\x04K\x01.")  # a pickle
        with pytest.raises(ValueError, match="refusing"):
            load_safetensors_only(path)


def test_tag_vocabulary_file(tmp_path):
    assert load_tag_vocabulary(None) == DEFAULT_TAGS
    good = tmp_path / "tags.json"
    good.write_text('{"terrain": ["a desert", "a forest"]}')
    assert load_tag_vocabulary(str(good)) == {"terrain": ["a desert", "a forest"]}
    bad = tmp_path / "bad.json"
    bad.write_text('{"terrain": ["only one"]}')
    with pytest.raises(ConfigError):
        load_tag_vocabulary(str(bad))


class _ClosingClient:
    """Stands in for B2's answer to a forbidden write: the connection is closed, then list is 403."""

    def __init__(self, list_denied: bool):
        self.list_denied = list_denied

    def put_object(self, **_):
        from botocore.exceptions import ConnectionClosedError

        raise ConnectionClosedError(endpoint_url="https://s3.xx-test-001.backblazeb2.com")

    def list_objects_v2(self, **_):
        if self.list_denied:
            raise ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                              "ListObjectsV2")
        return {}


@pytest.mark.parametrize("list_denied,expected", [(True, AccessDenied), (False, Exception)])
def test_a_write_closed_by_b2_is_diagnosed(list_denied, expected):
    from ray_video_labels.errors import StorageError
    from ray_video_labels.storage import Bucket

    bucket = Bucket(Credentials("id", "key", "bucket", "xx-test-001"), role="delivery")
    bucket.client = _ClosingClient(list_denied)
    with pytest.raises(expected) as info:
        bucket.put("runs/one/deliveries/x/v1/manifest.json", b"{}")
    if list_denied:
        assert "runs/one/deliveries/x/v1/" in str(info.value) and "setup-b2.md" in str(info.value)
    else:
        assert isinstance(info.value, StorageError)


def test_a_bad_key_is_told_apart_from_a_wrong_prefix():
    from botocore.exceptions import ClientError

    from ray_video_labels.errors import AccessDenied
    from ray_video_labels.storage import translate

    def err(code):
        return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "GetObject")

    bad = translate(err("InvalidAccessKeyId"), "root/", "delivery")
    assert isinstance(bad, AccessDenied) and bad.invalid_key and "B2_APPLICATION_KEY_2" in str(bad)
    assert "key ID or its secret is wrong" in str(bad)
    denied = translate(err("AccessDenied"), "root/")
    assert not denied.invalid_key and "do not cover it" in str(denied)


@pytest.mark.parametrize("list_code, invalid", [("InvalidAccessKeyId", True), ("SignatureDoesNotMatch", True),
                                                ("AccessDenied", False)])
def test_a_bare_403_on_head_or_a_closed_write_is_diagnosed_by_listing(list_code, invalid):
    """HEAD replies carry no error code and B2 closes the connection on a forbidden write: a list
    tells a bad key from a prefix the key does not cover, for both."""
    from botocore.exceptions import ClientError, ConnectionClosedError

    from ray_video_labels.errors import AccessDenied
    from ray_video_labels.storage import Bucket

    bucket = Bucket(Credentials("id", "key", "bucket", "xx-test-001"))

    def bare_403(**_):
        raise ClientError({"Error": {"Code": "403", "Message": "Forbidden"},
                           "ResponseMetadata": {"HTTPStatusCode": 403}}, "HeadObject")

    def coded(**_):
        raise ClientError({"Error": {"Code": list_code}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                          "ListObjectsV2")

    def closed(**_):
        raise ConnectionClosedError(endpoint_url="https://s3.xx-test-001.backblazeb2.com")

    bucket.client.head_object, bucket.client.list_objects_v2, bucket.client.put_object = bare_403, coded, closed
    for call in (lambda: bucket.head("root/_sample/uploads.json"), lambda: bucket.put("root/labels/x", b"x")):
        with pytest.raises(AccessDenied) as info:
            call()
        assert info.value.invalid_key is invalid
        assert ("key ID or its secret is wrong" in str(info.value)) is invalid
