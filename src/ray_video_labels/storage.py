"""B2 access over the S3-compatible API.

Two kinds of client, both tagged with the sample's user agent:

- boto3 clients (`s3_client`): listing, small reads and writes, the release and the delivery.
  They set `Config(user_agent_extra=USER_AGENT)`.
- `pyarrow.fs.S3FileSystem` (`arrow_filesystem`): the filesystem Ray Data reads clips and writes
  Parquet through. It has no user-agent parameter; the AWS SDK for C++ inside pyarrow appends
  `app/<id>` from the `AWS_SDK_UA_APP_ID` environment variable, which this module sets in the
  driver and `ray_env_vars()` passes to every Ray worker.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Iterator
from urllib.parse import urlparse

import boto3
import pyarrow.fs as pafs
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ConnectionClosedError, EndpointConnectionError

from .config import USER_AGENT, Credentials
from .errors import AccessDenied, PrerequisiteError, StorageError

# Tests point the clients at a local S3 server; real runs always use the B2 endpoint.
ENDPOINT_OVERRIDE: str | None = None

_DENIED_CODES = {"AccessDenied", "403", "Forbidden", "InvalidAccessKeyId", "SignatureDoesNotMatch",
                 "AllAccessDisabled"}


def endpoint_for(creds: Credentials) -> str:
    return ENDPOINT_OVERRIDE or creds.endpoint


def ray_env_vars() -> dict[str, str]:
    return {"AWS_SDK_UA_APP_ID": USER_AGENT}


def s3_client(creds: Credentials):
    return boto3.client(
        "s3",
        endpoint_url=endpoint_for(creds),
        region_name=creds.region,
        aws_access_key_id=creds.key_id,
        aws_secret_access_key=creds.key,
        config=Config(user_agent_extra=USER_AGENT, retries={"max_attempts": 5, "mode": "standard"},
                      connect_timeout=10, read_timeout=120),
    )


def arrow_filesystem(creds: Credentials) -> pafs.S3FileSystem:
    os.environ.update(ray_env_vars())
    url = urlparse(endpoint_for(creds))
    return pafs.S3FileSystem(
        access_key=creds.key_id,
        secret_key=creds.key,
        region=creds.region,
        endpoint_override=url.netloc,
        scheme=url.scheme,
        retry_strategy=pafs.AwsStandardS3RetryStrategy(max_attempts=5),
        connect_timeout=10,
        request_timeout=120,
    )


def is_denied(exc: BaseException) -> bool:
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        return err.get("Code") in _DENIED_CODES or status == 403
    text = str(exc)
    return any(t in text for t in ("AccessDenied", "ACCESS_DENIED", "HTTP response code: 403",
                                   "InvalidAccessKeyId", "SignatureDoesNotMatch"))


_INVALID_KEY_CODES = ("InvalidAccessKeyId", "SignatureDoesNotMatch")


def is_invalid_key(exc: BaseException) -> bool:
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code") in _INVALID_KEY_CODES
    return any(code in str(exc) for code in _INVALID_KEY_CODES)


def translate(exc: BaseException, prefix: str, role: str = "source") -> Exception:
    """Turn a boto3 or pyarrow error into a sample error that names the prefix, not the bucket."""
    if is_invalid_key(exc):
        return AccessDenied(prefix, role, invalid_key=True)
    if is_denied(exc):
        return AccessDenied(prefix, role)
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "unknown")
        if code in ("NoSuchBucket",):
            return StorageError(f"The {role} bucket does not exist (NoSuchBucket): check "
                                f"{'B2_BUCKET_NAME_2' if role == 'delivery' else 'B2_BUCKET_NAME'} "
                                "and B2_REGION.")
        return StorageError(f"B2 request under '{prefix}' failed ({code}). Retry; if it persists, "
                            "check https://status.backblaze.com.")
    if isinstance(exc, EndpointConnectionError):
        return StorageError("Cannot reach the B2 S3 endpoint: check B2_REGION and the network.")
    if isinstance(exc, BotoCoreError):
        return StorageError(f"B2 request under '{prefix}' failed ({type(exc).__name__}).")
    return StorageError(f"B2 request under '{prefix}' failed ({type(exc).__name__}).")


@dataclass
class Bucket:
    """One bucket seen through one key. `role` names the key in error messages."""

    creds: Credentials
    role: str = "source"

    def __post_init__(self) -> None:
        self.client = s3_client(self.creds)

    @property
    def name(self) -> str:
        return self.creds.bucket

    def list(self, prefix: str) -> Iterator[dict]:
        token = None
        while True:
            kwargs = {"Bucket": self.name, "Prefix": prefix, "MaxKeys": 1000}
            if token:
                kwargs["ContinuationToken"] = token
            try:
                page = self.client.list_objects_v2(**kwargs)
            except Exception as exc:  # noqa: BLE001 - mapped to sample errors
                raise translate(exc, prefix, self.role) from None
            yield from page.get("Contents", [])
            if not page.get("IsTruncated"):
                return
            token = page.get("NextContinuationToken")

    def get(self, key: str) -> bytes:
        try:
            return self.client.get_object(Bucket=self.name, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                raise PrerequisiteError(f"Object not found: {key}") from None
            raise translate(exc, key, self.role) from None
        except Exception as exc:  # noqa: BLE001
            raise translate(exc, key, self.role) from None

    def head(self, key: str) -> dict | None:
        try:
            return self.client.head_object(Bucket=self.name, Key=key)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return None
            if is_denied(exc) and not is_invalid_key(exc):
                # A HEAD reply has no body, so a bad key and a wrong prefix both arrive as a bare 403.
                raise self._diagnose_denied(key) from None
            raise translate(exc, key, self.role) from None
        except Exception as exc:  # noqa: BLE001
            raise translate(exc, key, self.role) from None

    def put(self, key: str, body: bytes, content_type: str = "application/octet-stream") -> dict:
        try:
            resp = self.client.put_object(Bucket=self.name, Key=key, Body=body, ContentType=content_type)
        except ConnectionClosedError:
            # B2 answers a write the key may not make by closing the connection, not with a 403.
            raise self._diagnose_write(key) from None
        except Exception as exc:  # noqa: BLE001
            raise translate(exc, key, self.role) from None
        return {"key": key, "size": len(body), "sha256": sha256(body), "version_id": resp.get("VersionId")}

    def delete_versions(self, prefix: str) -> int:
        """Delete every version of every key under `prefix` (used only on the sample's own prefixes)."""
        deleted = 0
        kwargs = {"Bucket": self.name, "Prefix": prefix}
        while True:
            try:
                page = self.client.list_object_versions(**kwargs)
            except Exception as exc:  # noqa: BLE001
                raise translate(exc, prefix, self.role) from None
            for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
                self.delete_version(item["Key"], item.get("VersionId"))
                deleted += 1
            if not page.get("IsTruncated"):
                return deleted
            kwargs["KeyMarker"] = page.get("NextKeyMarker")
            kwargs["VersionIdMarker"] = page.get("NextVersionIdMarker")

    def abort_multipart_uploads(self, prefix: str) -> int:
        """Abort unfinished multipart uploads under `prefix`: what a Parquet write cut off by an
        interruption leaves behind. They hold stored parts but are not listed as objects."""
        aborted = 0
        kwargs = {"Bucket": self.name, "Prefix": prefix}
        while True:
            try:
                page = self.client.list_multipart_uploads(**kwargs)
            except Exception as exc:  # noqa: BLE001
                raise translate(exc, prefix, self.role) from None
            for up in page.get("Uploads", []):
                try:
                    self.client.abort_multipart_upload(Bucket=self.name, Key=up["Key"], UploadId=up["UploadId"])
                except Exception as exc:  # noqa: BLE001
                    raise translate(exc, up["Key"], self.role) from None
                aborted += 1
            if not page.get("IsTruncated"):
                return aborted
            kwargs["KeyMarker"] = page.get("NextKeyMarker")
            kwargs["UploadIdMarker"] = page.get("NextUploadIdMarker")

    def _diagnose_denied(self, key: str) -> Exception:
        """Tell a bad key from a prefix the key does not cover: a list reply carries B2's error code."""
        parent = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
        try:
            self.client.list_objects_v2(Bucket=self.name, Prefix=parent, MaxKeys=1)
        except Exception as exc:  # noqa: BLE001
            return AccessDenied(parent or key, self.role, invalid_key=is_invalid_key(exc))
        return AccessDenied(key, self.role)

    def _diagnose_write(self, key: str) -> Exception:
        parent = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
        try:
            self.client.list_objects_v2(Bucket=self.name, Prefix=parent, MaxKeys=1)
        except Exception as exc:  # noqa: BLE001
            if is_denied(exc):
                return AccessDenied(parent or key, self.role, invalid_key=is_invalid_key(exc))
        return StorageError(f"B2 closed the connection while writing under '{parent or key}'. Retry; "
                            "if it persists, check the key's capabilities in docs/setup-b2.md.")

    def delete_exact_key_versions(self, key: str) -> int:
        """Delete every version of exactly `key` (not of keys that merely start with it)."""
        deleted = 0
        try:
            page = self.client.list_object_versions(Bucket=self.name, Prefix=key, MaxKeys=1000)
        except Exception as exc:  # noqa: BLE001
            raise translate(exc, key, self.role) from None
        for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
            if item["Key"] == key:
                self.delete_version(key, item.get("VersionId"))
                deleted += 1
        return deleted

    def delete_version(self, key: str, version_id: str | None) -> None:
        kwargs = {"Bucket": self.name, "Key": key}
        if version_id and version_id != "null":
            kwargs["VersionId"] = version_id
        try:
            self.client.delete_object(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise translate(exc, key, self.role) from None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def arrow_path(bucket: str, key: str) -> str:
    return f"{bucket}/{key}"
